/* Contiguous tensor primitives. Capacities are exact element counts. */
#include "checked_float_buffer.h"
#include <string.h>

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
int tensor_relative_probs_f32_checked(const float *a, const float *b,
                                      float *output, size_t a_n, size_t b_n,
                                      size_t output_n, size_t rows,
                                      size_t heads, size_t qdim, size_t pdim) {
  CHECK(WRITE && READ(a) && READ(b) && rows && heads && qdim && pdim);
  CHECK(rows <= 32768 && heads <= 1024 && qdim <= 4096 && pdim <= 4096);
  CHECK(matrix(output_n, heads * rows, rows) &&
        matrix(a_n, rows * heads, 2 * qdim + pdim) &&
        matrix(b_n, 2 * rows - 1, heads * pdim));
  size_t stride = a_n / rows;
  for (size_t h = 0; h < heads; h++)
    for (size_t i = 0; i < rows; i++) {
      const float *q = a + i * stride;
      float *dst = output + (h * rows + i) * rows;
      float peak = -INFINITY;
      for (size_t j = 0; j < rows; j++) {
        const float *k = a + j * stride + (heads + h) * qdim;
        const float *pos = b + ((rows - 1 - i + j) * heads + h) * pdim;
        float v = 0;
        for (size_t l = 0; l < qdim; l++)
          v += q[h * qdim + l] * k[l];
        for (size_t l = 0; l < pdim; l++)
          v += q[2 * heads * qdim + h * pdim + l] * pos[l];
        dst[j] = v;
        peak = fmaxf(peak, v);
      }
      float sum = 0;
      for (size_t j = 0; j < rows; j++)
        sum += (dst[j] = expf(dst[j] - peak));
      for (size_t j = 0; j < rows; j++)
        dst[j] /= sum;
    }
  DONE;
}

int tensor_head_mix_f32_checked(const float *a, const float *b, float *output,
                                size_t a_n, size_t b_n, size_t output_n,
                                size_t rows, size_t heads) {
  CHECK(WRITE && READ(a) && READ(b) && a_n == output_n && rows && heads &&
        !(a_n % rows) && !(a_n / rows % heads) && !(b_n % rows) &&
        !(b_n / rows % rows) && b_n / rows / rows >= heads);
  size_t d = a_n / rows / heads;
  for (size_t i = 0; i < rows; i++)
    for (size_t h = 0; h < heads; h++) {
      float *y = output + (i * heads + h) * d;
      memset(y, 0, d * sizeof(float));
      for (size_t j = 0; j < rows; j++) {
        float p = b[(h * rows + i) * rows + j];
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
  size_t d = past_bias_n, t = a_n / d, k = symmetric_n / d, half = k / 2;
  CHECK(a_n == output_n && d == center_bias_n && !(a_n % d) && k % 2 &&
        !(symmetric_n % d) && matrix(causal_n, d, half + 1) &&
        matrix(gain_n, symmetric_n, 2));
  for (size_t i = 0; i < t; i++)
    for (size_t j = 0; j < d; j++) {
      float u = past_bias[j], v = center_bias[j], s = 1;
      for (size_t h = 0; h < k; h++) {
        if (i + h < half || i + h - half >= t)
          continue;
        float x = a[(i + h - half) * d + j];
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
    float angle = atanf(x / (width / 6.283185307179586f));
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
