"""Independent reference for straight RGBA8 masked replacement."""
import numpy as np


def reference(a, b, mask):
    # Work in float64 with exact integer numerators, dividing only at the end.
    left, right = a.astype(np.float64), b.astype(np.float64)
    m = mask[:, None].astype(np.float64)
    weights = np.column_stack((255 - m, m))
    alpha = weights * np.column_stack((left[:, 3], right[:, 3]))
    total = alpha.sum(axis=1, keepdims=True)
    colors = np.stack((left[:, :3], right[:, :3]), axis=1)
    rgb = np.einsum("ij,ijk->ik", alpha, colors) / np.maximum(total, 1)
    result = np.floor(np.column_stack((rgb, total / 255)) + 0.5).astype(np.uint8)
    result[total[:, 0] == 0] = a[total[:, 0] == 0]
    result[mask == 255] = b[mask == 255]
    return result
