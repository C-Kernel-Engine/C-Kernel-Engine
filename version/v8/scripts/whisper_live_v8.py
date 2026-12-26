"""Pause selection for clients feeding bounded live audio to CKE Whisper."""

from __future__ import annotations

import numpy as np


def live_pause_block(power, *, at_limit: bool) -> int | None:
    """Return an exclusive cut in 20 ms blocks, or None if no pause is clear.

    Input is mono mean square power per block. Only relative power is used,
    so changing capture gain does not invalidate an otherwise clear valley.
    Keep both halves of a pause: resume at the returned block, without
    trimming, skipping or repeating any audio. A cut is not a transcript
    commit: callers must still validate the decoder result.
    """
    values = np.asarray(power, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("expected a vector of finite nonnegative block powers")
    first = 12 * 50
    if len(values) < first:
        return None
    floor, loud = np.percentile(values, [10, 90])
    if loud <= 0:
        return None
    # Require at least 16 dB contrast with loud speech and stay within
    # 4 dB of the observed floor. Allow digital silence in clean captures.
    ceiling = min(loud / 40, max(floor * 2.5, loud / 10000))
    quiet = values <= ceiling
    # Prefer a long pause. Only relax to 120 ms when the buffer is full.
    for width in ((18, 12, 6) if at_limit else (18,)):
        means = np.convolve(values, np.ones(width) / width, mode="valid")
        runs = np.convolve(quiet.astype(int), np.ones(width, dtype=int), mode="valid")
        starts = np.flatnonzero(runs == width)
        starts = starts[starts + width // 2 >= first]
        if starts.size:
            best = int(starts[np.argmin(means[starts])])
            if np.any(values[:best] >= loud):
                return best + width // 2
    return None
