"""Optional compiled loops for the independent CPU oracle, never used by CKE."""
import numpy as np
from numba import njit, prange, vectorize


@vectorize(["float32(float32)"])
def expf(x):
    return np.exp(x)


@vectorize(["float32(float32)"])
def tanhf(x):
    return np.tanh(x)


@vectorize(["float32(float32)"])
def log1pf(x):
    return np.log1p(x)


@njit(parallel=True)
def lanes(x, matrix):
    result = np.empty(len(matrix), np.float32)
    for i in prange(len(matrix)):
        sums = np.zeros(8, np.float32)
        for j in range(0, x.size, 8):
            for lane in range(8):
                bits = np.uint32(matrix[i, j + lane]) << 16
                sums[lane] += np.uint32(bits).view(np.float32) * x[j + lane]
        for stride in (1, 2, 4):
            for j in range(0, 8, stride * 2):
                sums[j] += sums[j + stride]
        result[i] = sums[0]
    return result


@njit(parallel=True)
def mx(x, codes, exponents, nrows):
    palette = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.,
                        -0., -.5, -1., -1.5, -2., -3., -4., -6.], np.float32)
    groups = x.size // 32
    y = np.zeros(nrows, np.float32)
    for i in prange(nrows):
        acc = np.float32(0.)
        for b in range(groups):
            partial = np.float32(0.)
            for j in range(32):
                k = b * 32 + j
                byte = codes[(i * x.size + k) // 2]
                partial += palette[(byte >> ((j % 2) * 4)) & 15] * x[k]
            acc += np.ldexp(partial, np.int32(exponents[i * groups + b]) - np.int32(127))
        y[i] = acc
    return y
