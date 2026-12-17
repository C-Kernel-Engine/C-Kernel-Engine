"""Independent Q8_0 block math for discontinuous activation rounding tests."""
import numpy as np


def projection(x, weights):
    """Quantize original FP32 operands, then reproduce the declared eight-lane FMA order."""
    rows, width = x.shape
    blocks = x.reshape(rows, -1, 32)
    peak = abs(blocks).max(-1, keepdims=True)
    dx = (peak / 127).astype("f2").astype("f4")
    inv = np.divide(127, peak, where=dx > 0, out=np.zeros_like(dx))
    codes = np.rint(blocks * inv).clip(-127, 127).astype("i4").reshape(rows, -1, 8, 4)
    result = np.empty((rows, len(weights)), "f4")
    for start in range(0, len(weights), 2048):
        part = weights[start:start+2048].reshape(-1, width // 32, 32)
        dw = (abs(part).max(-1, keepdims=True)/127).astype("f2").astype("f4")
        np.maximum(dw, 2**-24, out=dw)
        quants = np.rint(part/dw).clip(-127, 127).astype("i4").reshape(len(part), -1, 8, 4)
        for row in range(rows):
            dots = np.einsum("nbij,bij->nbi", quants, codes[row])
            scales = dw * dx[row]
            lanes = np.zeros((len(part), 8), "f4")
            for block in range(width // 32):
                # Integer dot times FP32 scale in FP64, then one rounding into FP32.
                lanes[:] = lanes + dots[:, block] * scales[:, block]
            pairs = lanes[:, :4] + lanes[:, 4:]
            sums = pairs[:, :2] + pairs[:, 2:]
            result[row, start:start+len(part)] = sums[:, 0] + sums[:, 1]
    return result
