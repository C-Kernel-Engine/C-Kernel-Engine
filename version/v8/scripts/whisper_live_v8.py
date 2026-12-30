"""Pause selection for clients feeding bounded live audio to CKE Whisper."""

from __future__ import annotations

import math
from statistics import quantiles


def live_pause_block(power, *, at_limit: bool) -> int | None:
    """Return an exclusive cut in 20 ms blocks, or None if no pause is clear.

    Input is mono mean square power per block. Only relative power is used,
    so changing capture gain does not invalidate an otherwise clear valley.
    Keep both halves of a pause: resume at the returned block, without
    trimming, skipping or repeating any audio. A cut is not a transcript
    commit: callers must still validate the decoder result.
    """
    if getattr(power, "ndim", 1) != 1:
        raise ValueError("expected a vector of finite nonnegative block powers")
    try:
        values = [float(value) for value in power]
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid block power") from exc
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("expected a vector of finite nonnegative block powers")
    first = 12 * 50
    if len(values) < first:
        return None
    # Inclusive deciles use the same linear interpolation as percentile.
    deciles = quantiles(values, n=10, method="inclusive")
    floor, loud = deciles[0], deciles[-1]
    if loud <= 0:
        return None
    ceiling = min(loud / 40, max(floor * 2.5, loud / 10000))
    # Prefer a long pause. Only relax to 120 ms when the buffer is full.
    for width in ((18, 12, 6) if at_limit else (18,)):
        run = 0
        best = None
        lowest = math.inf
        for end, value in enumerate(values, 1):
            run = run + 1 if value <= ceiling else 0
            if run < width or end - width // 2 < first:
                continue
            total = math.fsum(values[end-width:end])
            if total < lowest:
                best, lowest = end - width, total
        if best is not None and any(value >= loud for value in values[:best]):
            return best + width // 2
    return None
