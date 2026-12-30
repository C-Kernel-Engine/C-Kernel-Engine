"""Independent CPU projection inputs and FP64 oracles. Never loads a candidate."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.sweep_projection_contracts import blocks


def q6_requantized_oracle(x, logical):
    """Diagnostic only. Emulate ik's Q6_K to Q8_0_R8 weight conversion on this fixture."""
    groups = logical.astype(np.float32).reshape(-1, 32)
    scale = np.max(np.abs(groups), axis=1, keepdims=True) / np.float32(127)
    quantized = np.rint(groups * np.reciprocal(np.where(scale == 0, 1, scale)))
    decoded = (quantized * scale.astype(np.float16)).reshape(logical.shape)
    return x.astype(float) @ decoded.astype(float).T


def fixture(kind, m, n, k, *, diagnostic=False):
    rng = np.random.default_rng(73)
    x = rng.integers(-3, 4, (m, k)).astype('f4') / 16
    # Align 32-value ik Q8_2_X4 and 256-value Q8_K maxima. Both scales are dyadic.
    if kind.endswith('_k'):
        x[:, ::32] = -127/16
    elif kind.endswith('_0'):
        x[:, ::32] = 127/16
    w, logical = blocks(rng.integers(-7, 8, (n, k)).astype('f4') / 16, kind, rng)
    result = x, w, x.astype(float) @ logical.astype(float).T
    if diagnostic:
        return (*result, q6_requantized_oracle(x, logical) if kind == 'q6_k' else None)
    return result


if __name__ == "__main__":
    folder, kind, *dims = sys.argv[1:]
    arrays = fixture(kind, *map(int, dims), diagnostic=True)
    for name, data in zip(("x", "w", "expected", "converted"), arrays, strict=True):
        if data is not None:
            data.tofile(Path(folder) / name)
