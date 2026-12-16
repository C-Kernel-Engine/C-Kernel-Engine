/* Contiguous FP32 tensor transforms for checked, bounded graphs. */
#include "checked_float_buffer.h"
#include <string.h>
static int valid(const float *x, size_t n, const float *y, size_t m) {
  return ck_checked_region(x, n) && !ck_checked_overlap(x, n, y, m) &&
         ck_checked_finite(x, n);
}

int ck_column_slice_f32_checked(const float *input, size_t input_elements,
                                float *output, size_t output_elements, size_t r,
                                size_t c, size_t n, size_t start) {
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (!n || n > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (input_elements != r * c || output_elements != r * n ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;

  if (start > c || n > c - start)
    return -1;
  for (size_t i = 0; i < r; i++)
    memcpy(output + i * n, input + i * c + start, n * sizeof(float));
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_concat_flat_f32_checked(const float *left, size_t left_elements,
                               const float *right, size_t right_elements,
                               float *output, size_t output_elements, size_t a,
                               size_t b, size_t total) {
  if (!a || a > SIZE_MAX / sizeof(float))
    return -1;
  if (!b || b > SIZE_MAX / sizeof(float))
    return -1;
  if (!total || total > SIZE_MAX / sizeof(float))
    return -1;
  if (left_elements != a || right_elements != b || output_elements != total ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(left, left_elements, output, output_elements))
    return -1;
  if (!valid(right, right_elements, output, output_elements))
    return -1;

  if (a > total || b != total - a)
    return -1;
  memcpy(output, left, a * sizeof(float));
  memcpy(output + a, right, b * sizeof(float));
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_mean_rows_f32_checked(const float *input, size_t input_elements,
                             float *output, size_t output_elements, size_t r,
                             size_t c) {
  if (!c || c > SIZE_MAX / sizeof(float))
    return -1;
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (input_elements != r * c || output_elements != c ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;

  for (size_t j = 0; j < c; j++) {
    double sum = 0;
    for (size_t i = 0; i < r; i++)
      sum += input[i * c + j];
    output[j] = (float)(sum / r);
  }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_silu_flat_f32_checked(const float *input, size_t input_elements,
                             float *output, size_t output_elements, size_t n) {
  if (!n || n > SIZE_MAX / sizeof(float))
    return -1;
  if (input_elements != n || output_elements != n ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  for (size_t i = 0; i < n; i++)
    output[i] = input[i] / (1 + expf(-input[i]));
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_gelu_tanh_mul_f32_checked(const float *gate, size_t gate_elements,
                                 const float *up, size_t up_elements,
                                 float *output, size_t output_elements,
                                 size_t n) {
  if (!n || n > SIZE_MAX / sizeof(float))
    return -1;
  if (gate_elements != n || up_elements != n || output_elements != n ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(gate, gate_elements, output, output_elements))
    return -1;
  if (!valid(up, up_elements, output, output_elements))
    return -1;

  for (size_t i = 0; i < n; i++) {
    float x = gate[i];
    output[i] = up[i] * 0.5f * x *
                (1 + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
  }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_scale_shift_rows_f32_checked(const float *input, size_t input_elements,
                                    const float *scale, size_t scale_elements,
                                    const float *shift, size_t shift_elements,
                                    float *output, size_t output_elements,
                                    size_t r, size_t c) {
  if (!c || c > SIZE_MAX / sizeof(float))
    return -1;
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (input_elements != r * c || scale_elements != c || shift_elements != c ||
      output_elements != r * c || !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  if (!valid(scale, scale_elements, output, output_elements))
    return -1;
  if (!valid(shift, shift_elements, output, output_elements))
    return -1;
  for (size_t i = 0; i < r * c; i++) {
    size_t j = i % c;
    output[i] = input[i] * scale[j] + shift[j];
  }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_adaptive_residual_rows_f32_checked(
    const float *input, size_t input_elements, const float *scale,
    size_t scale_elements, const float *residual, size_t residual_elements,
    float *output, size_t output_elements, size_t r, size_t c) {
  if (!c || c > SIZE_MAX / sizeof(float))
    return -1;
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (input_elements != r * c || scale_elements != c ||
      residual_elements != r * c || output_elements != r * c ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  if (!valid(scale, scale_elements, output, output_elements))
    return -1;
  if (!valid(residual, residual_elements, output, output_elements))
    return -1;
  for (size_t i = 0; i < r * c; i++) {
    size_t j = i % c;
    output[i] = input[i] * tanhf(scale[j]) + residual[i];
  }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_adaptive_scale_rows_f32_checked(const float *input,
                                       size_t input_elements,
                                       const float *scale,
                                       size_t scale_elements, float *output,
                                       size_t output_elements, size_t r,
                                       size_t c) {
  if (!c || c > SIZE_MAX / sizeof(float))
    return -1;
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (input_elements != r * c || scale_elements != c ||
      output_elements != r * c || !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  if (!valid(scale, scale_elements, output, output_elements))
    return -1;
  for (size_t i = 0; i < r * c; i++) {
    size_t j = i % c;
    output[i] = input[i] * (1 + scale[j]);
  }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_rotary_pairs_f32_checked(const float *input, size_t input_elements,
                                const float *angles, size_t angles_elements,
                                float *output, size_t output_elements,
                                size_t n) {
  if (!n || n > SIZE_MAX / sizeof(float))
    return -1;
  if (input_elements != n || angles_elements != n || output_elements != n ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  if (!valid(angles, angles_elements, output, output_elements))
    return -1;

  if (n % 2)
    return -1;
  for (size_t i = 0; i < n; i += 2) {
    float x = input[i], y = input[i + 1], cs = angles[i], sn = angles[i + 1];
    output[i] = x * cs - y * sn;
    output[i + 1] = x * sn + y * cs;
  }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_attention_additive_bias_f32_checked(
    const float *query, size_t query_elements, const float *key,
    size_t key_elements, const float *value, size_t value_elements,
    const float *bias, size_t bias_elements, float *output,
    size_t output_elements, size_t r, size_t h, size_t d) {
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!h || h > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (!d || d > SIZE_MAX / sizeof(float) / (r * h))
    return -1;
  if (!r || r > SIZE_MAX / sizeof(float))
    return -1;
  if (!r || r > SIZE_MAX / sizeof(float) / (r))
    return -1;
  if (!h || h > SIZE_MAX / sizeof(float) / (r * r))
    return -1;
  if (query_elements != r * h * d || key_elements != r * h * d ||
      value_elements != r * h * d || bias_elements != r * r * h ||
      output_elements != r * h * d ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(query, query_elements, output, output_elements))
    return -1;
  if (!valid(key, key_elements, output, output_elements))
    return -1;
  if (!valid(value, value_elements, output, output_elements))
    return -1;
  if (!valid(bias, bias_elements, output, output_elements))
    return -1;

  for (size_t i = 0; i < r; i++)
    for (size_t a = 0; a < h; a++) {
      size_t q = (i * h + a) * d;
      double denom = 0, peak = -INFINITY;
      for (size_t j = 0; j < r; j++) {
        size_t k = (j * h + a) * d;
        double s = bias[(i * r + j) * h + a];
        for (size_t z = 0; z < d; z++)
          s += (double)query[q + z] * key[k + z];
        double next = fmax(peak, s), keep = exp(peak - next),
               add = exp(s - next);
        denom = denom * keep + add;
        peak = next;
        for (size_t z = 0; z < d; z++)
          output[q + z] =
              (float)((j ? output[q + z] * keep : 0) + add * value[k + z]);
      }
      for (size_t z = 0; z < d; z++)
        output[q + z] /= (float)denom;
    }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_frame_group_norm_f32_checked(const float *input, size_t input_elements,
                                    const float *gamma, size_t gamma_elements,
                                    const float *beta, size_t beta_elements,
                                    float *output, size_t output_elements,
                                    size_t t, size_t s, size_t g, size_t d) {
  if (!g || g > SIZE_MAX / sizeof(float))
    return -1;
  if (!d || d > SIZE_MAX / sizeof(float) / (g))
    return -1;
  if (!t || t > SIZE_MAX / sizeof(float))
    return -1;
  if (!s || s > SIZE_MAX / sizeof(float) / (t))
    return -1;
  if (!g || g > SIZE_MAX / sizeof(float) / (t * s))
    return -1;
  if (!d || d > SIZE_MAX / sizeof(float) / (t * s * g))
    return -1;
  if (input_elements != t * s * g * d || gamma_elements != g * d ||
      beta_elements != g * d || output_elements != t * s * g * d ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  if (!valid(gamma, gamma_elements, output, output_elements))
    return -1;
  if (!valid(beta, beta_elements, output, output_elements))
    return -1;

  for (size_t f = 0; f < t; f++)
    for (size_t a = 0; a < g; a++) {
      double mean = 0, var = 0;
      for (size_t i = 0; i < s; i++)
        for (size_t j = 0; j < d; j++)
          mean += input[((f * s + i) * g + a) * d + j];
      mean /= s * d;
      for (size_t i = 0; i < s; i++)
        for (size_t j = 0; j < d; j++) {
          double x = input[((f * s + i) * g + a) * d + j] - mean;
          var += x * x;
        }
      double inv = 1 / sqrt(var / (s * d) + 1e-5);
      for (size_t i = 0; i < s; i++)
        for (size_t j = 0; j < d; j++) {
          size_t k = a * d + j, n = (f * s + i) * g * d + k;
          output[n] = (float)((input[n] - mean) * inv) * gamma[k] + beta[k];
        }
    }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_causal_replicate_volume_columns_f32_checked(
    const float *input, size_t input_elements, float *output,
    size_t output_elements, size_t t, size_t h, size_t w, size_t c, size_t k) {
  if (!t || t > SIZE_MAX / sizeof(float))
    return -1;
  if (!h || h > SIZE_MAX / sizeof(float) / (t))
    return -1;
  if (!w || w > SIZE_MAX / sizeof(float) / (t * h))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (t * h * w))
    return -1;
  if (!t || t > SIZE_MAX / sizeof(float))
    return -1;
  if (!h || h > SIZE_MAX / sizeof(float) / (t))
    return -1;
  if (!w || w > SIZE_MAX / sizeof(float) / (t * h))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (t * h * w))
    return -1;
  if (!k || k > SIZE_MAX / sizeof(float) / (t * h * w * c))
    return -1;
  if (!k || k > SIZE_MAX / sizeof(float) / (t * h * w * c * k))
    return -1;
  if (!k || k > SIZE_MAX / sizeof(float) / (t * h * w * c * k * k))
    return -1;
  if (input_elements != t * h * w * c ||
      output_elements != t * h * w * c * k * k * k ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;

  if (!(k % 2))
    return -1;
  size_t pos = 0;
  for (size_t f = 0; f < t; f++)
    for (size_t y = 0; y < h; y++)
      for (size_t x = 0; x < w; x++)
        for (size_t a = 0; a < c; a++)
          for (size_t z = 0; z < k; z++)
            for (size_t i = 0; i < k; i++)
              for (size_t j = 0; j < k; j++) {
                size_t tf = f + z >= k - 1 ? f + z - (k - 1) : 0;
                size_t row = y + i >= k / 2 ? y + i - k / 2 : 0,
                       col = x + j >= k / 2 ? x + j - k / 2 : 0;
                output[pos++] = input[((tf * h + (row < h ? row : h - 1)) * w +
                                       (col < w ? col : w - 1)) *
                                          c +
                                      a];
              }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_video_depth_to_space_f32_checked(const float *input,
                                        size_t input_elements, float *output,
                                        size_t output_elements, size_t t,
                                        size_t h, size_t w, size_t c, size_t u,
                                        size_t p) {
  if (!t || t > SIZE_MAX / sizeof(float))
    return -1;
  if (!h || h > SIZE_MAX / sizeof(float) / (t))
    return -1;
  if (!w || w > SIZE_MAX / sizeof(float) / (t * h))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (t * h * w))
    return -1;
  if (!u || u > SIZE_MAX / sizeof(float) / (t * h * w * c))
    return -1;
  if (!p || p > SIZE_MAX / sizeof(float) / (t * h * w * c * u))
    return -1;
  if (!p || p > SIZE_MAX / sizeof(float) / (t * h * w * c * u * p))
    return -1;
  if (input_elements != t * h * w * c * u * p * p ||
      output_elements != t * h * w * c * u * p * p ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;

  size_t packed = 0;
  for (size_t f = 0; f < t; f++)
    for (size_t y = 0; y < h; y++)
      for (size_t x = 0; x < w; x++)
        for (size_t a = 0; a < c; a++)
          for (size_t z = 0; z < u; z++)
            for (size_t i = 0; i < p; i++)
              for (size_t j = 0; j < p; j++) {
                size_t expanded =
                    ((((f * u + z) * h + y) * p + i) * w * p + x * p + j) * c +
                    a;
                output[expanded] = input[packed];
                packed++;
              }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_video_space_to_depth_f32_checked(const float *input,
                                        size_t input_elements, float *output,
                                        size_t output_elements, size_t t,
                                        size_t h, size_t w, size_t c, size_t u,
                                        size_t p) {
  if (!t || t > SIZE_MAX / sizeof(float))
    return -1;
  if (!h || h > SIZE_MAX / sizeof(float) / (t))
    return -1;
  if (!w || w > SIZE_MAX / sizeof(float) / (t * h))
    return -1;
  if (!c || c > SIZE_MAX / sizeof(float) / (t * h * w))
    return -1;
  if (!u || u > SIZE_MAX / sizeof(float) / (t * h * w * c))
    return -1;
  if (!p || p > SIZE_MAX / sizeof(float) / (t * h * w * c * u))
    return -1;
  if (!p || p > SIZE_MAX / sizeof(float) / (t * h * w * c * u * p))
    return -1;
  if (input_elements != t * h * w * c * u * p * p ||
      output_elements != t * h * w * c * u * p * p ||
      !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;

  size_t packed = 0;
  for (size_t f = 0; f < t; f++)
    for (size_t y = 0; y < h; y++)
      for (size_t x = 0; x < w; x++)
        for (size_t a = 0; a < c; a++)
          for (size_t z = 0; z < u; z++)
            for (size_t i = 0; i < p; i++)
              for (size_t j = 0; j < p; j++) {
                size_t expanded =
                    ((((f * u + z) * h + y) * p + i) * w * p + x * p + j) * c +
                    a;
                output[packed] = input[expanded];
                packed++;
              }
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}

int ck_euler_update_f32_checked(const float *input, size_t input_elements,
                                const float *velocity, size_t velocity_elements,
                                const float *step, size_t step_elements,
                                float *output, size_t output_elements, size_t n,
                                size_t one) {
  if (!n || n > SIZE_MAX / sizeof(float))
    return -1;
  if (!one || one > SIZE_MAX / sizeof(float))
    return -1;
  if (input_elements != n || velocity_elements != n || step_elements != one ||
      output_elements != n || !ck_checked_region(output, output_elements))
    return -1;
  if (!valid(input, input_elements, output, output_elements))
    return -1;
  if (!valid(velocity, velocity_elements, output, output_elements))
    return -1;
  if (!valid(step, step_elements, output, output_elements))
    return -1;
  if (one != 1)
    return -1;
  for (size_t i = 0; i < n; i++)
    output[i] = input[i] + velocity[i] * step[0];
  return ck_checked_finite(output, output_elements) ? 0 : -2;
}
