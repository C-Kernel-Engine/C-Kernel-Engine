/* FP32 Muon with Nesterov momentum and five quintic Newton-Schulz steps.
 * Algorithm reference: https://github.com/KellerJordan/Muon
 * Prepare weight and momentum candidates in disjoint caller-owned scratch.
 * Keep the live state untouched until all selected matrices are valid. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>

int ck_muon_prepare_f32(const float *grad, const float *weight, const float *momentum,
                        float *scratch, size_t capacity, size_t rows, size_t cols,
                        float lr, float decay)
{
    if (!rows || !cols || rows > (1u << 24) / cols ||
        !isfinite(lr) || lr < 0 || !isfinite(decay) || decay < 0) return -1;
    const size_t n = rows * cols;
    const size_t m = rows < cols ? rows : cols, k = n / m;
    const size_t need = 3*n + 2*m*m;
    const uintptr_t dst = (uintptr_t)scratch;
    if (!scratch || capacity < need || dst % _Alignof(float) ||
        dst > UINTPTR_MAX - need*sizeof(float)) return -1;
    const float *readers[] = {grad, weight, momentum};
    for (size_t i = 0; i < 3; ++i) {
        uintptr_t src = (uintptr_t)readers[i];
        if (!src || src % _Alignof(float) || src > UINTPTR_MAX - n*sizeof(float) ||
            (dst < src+n*sizeof(float) && src < dst+need*sizeof(float))) return -1;
    }

    float *next = scratch + n, *x = scratch + 2*n;
    float *gram = x + n, *poly = gram + m*m;
    double norm = 0;
    for (size_t i = 0; i < n; ++i) {
        next[i] = 0.95f*momentum[i] + 0.05f*grad[i];
        float v = 0.05f*grad[i] + 0.95f*next[i];
        if (!isfinite(v) || !isfinite(weight[i])) return -2;
        norm += (double)v*v;
        x[rows > cols ? (i%cols)*rows + i/cols : i] = v;
    }
    double scale = 1.0 / (sqrt(norm) + 1e-7);
    for (size_t i = 0; i < n; ++i) x[i] = (float)(x[i]*scale);

    /* The smaller dimension owns the square Gram matrix. */
    float *tmp = scratch;
    for (int step = 0; step < 5; ++step) {
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j <= i; ++j) {
                double dot = 0;
                for (size_t t = 0; t < k; ++t) dot += (double)x[i*k+t]*x[j*k+t];
                gram[i*m+j] = gram[j*m+i] = (float)dot;
            }
        }
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double dot = 0;
                for (size_t t = 0; t < m; ++t) dot += (double)gram[i*m+t]*gram[j*m+t];
                poly[i*m+j] = (float)(2.0315*dot - 4.775*gram[i*m+j]);
            }
        }
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < k; ++j) {
                double value = 3.4445*x[i*k+j];
                for (size_t t = 0; t < m; ++t) value += (double)poly[i*m+t]*x[t*k+j];
                tmp[i*k+j] = (float)value;
            }
        }
        float *swap = x;
        x = tmp;
        tmp = swap;
    }
    /* Odd iteration count leaves x in scratch. Stage the inverse transpose
     * separately before publishing the candidate in original matrix order. */
    double aspect = rows > cols ? sqrt((double)rows/cols) : 1.0;
    for (size_t i = 0; i < n; ++i) {
        float u = x[rows > cols ? (i%cols)*rows + i/cols : i];
        tmp[i] = (float)((1.0 - (double)lr*decay)*weight[i] - lr*aspect*u);
        if (!isfinite(tmp[i])) return -2;
    }
    for (size_t i = 0; i < n; ++i) scratch[i] = tmp[i];
    return 0;
}
