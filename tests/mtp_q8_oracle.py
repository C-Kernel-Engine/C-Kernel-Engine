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


def expert_projection(x, weights):
    """One routed row. Compute Q4_K × Q8_K integer terms before FP32 scaling."""
    blocks = x.reshape(-1, 256)
    peaks = blocks[np.arange(len(blocks)), np.abs(blocks).argmax(1)]
    inv = np.divide(-127, peaks, out=np.zeros_like(peaks), where=peaks != 0)
    dx = np.divide(1, inv, out=np.zeros_like(inv), where=inv != 0)
    q = np.rint(blocks * inv[:, None]).clip(-128, 127).astype("i4").reshape(-1, 8, 32)
    w = weights.reshape(len(weights), -1, 8, 32)
    low = np.maximum(-w.min(-1), 0)
    step = (np.maximum(w.max(-1), 0) + low) / 15

    def levels(values):
        d = np.maximum((values.max(-1)/63).astype("f2").astype("f4"), 2**-24)
        return d, np.rint(values/d[..., None]).clip(0, 63).astype("i4")

    scale, sc = levels(step)
    minimum, mn = levels(low)
    step = sc.astype("f4") * scale[..., None]
    bias = mn.astype("f4") * minimum[..., None]
    codes = np.rint((w+bias[..., None])/np.where(step > 0, step, 1)[..., None]).clip(0, 15)
    dots = (codes.astype("i4") * q * sc[..., None]).reshape(len(w), -1, 8, 8, 4)
    dots = dots.sum((2, 4), dtype="i4")
    offsets = (mn * q.sum(-1, dtype="i4")).reshape(len(w), -1, 4, 2).sum(-1, dtype="i4")

    def reduce(terms, factors):
        acc = np.zeros_like(terms[:, 0], dtype="f4")
        for i in range(len(dx)):
            acc[:] = acc + terms[:, i] * factors[:, i, None]
        while acc.shape[-1] > 1:
            a, b = np.split(acc, 2, axis=-1)
            acc = a + b
        return acc[:, 0]

    return reduce(dots, scale * dx) + reduce(offsets, -minimum * dx)
