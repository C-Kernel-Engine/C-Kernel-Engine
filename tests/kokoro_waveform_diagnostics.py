"""Numerical reporting for generated Kokoro speech, independent of execution."""
import numpy as np


WAVEFORM_LIMIT = 2e-4


def waveform_report(actual, reference):
    """Measure the valid float waveform before PCM16 clipping and rounding."""
    if actual.ndim != 1 or actual.shape != reference.shape or not actual.size:
        raise ValueError('expected matching nonempty waveform vectors')
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError('nonfinite waveform')
    point = int(np.argmax(np.abs(delta)))
    peak = float(abs(delta[point]))
    return dict(status='fail' if peak > WAVEFORM_LIMIT else 'pass',
                tolerance=WAVEFORM_LIMIT, max_diff=peak, worst_index=point,
                samples=int(delta.size), actual=float(actual[point]),
                reference=float(reference[point]),
                rmse=float(np.sqrt(np.mean(delta * delta))))


def phase_report(actual, reference):
    """Report branch crossings separately. The convolution consumes raw angles."""
    if actual.ndim != 2 or actual.shape != reference.shape or not actual.size:
        raise ValueError('expected matching nonempty [bin, frame] arrays')
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError('nonfinite phase')
    peak = np.unravel_index(np.argmax(abs(delta)), delta.shape)
    return dict(raw_max_abs=float(abs(delta[peak])),
                wrapped_max_abs=float(np.max(abs((delta + np.pi) % (2 * np.pi) - np.pi))),
                across_cut=int(np.count_nonzero(abs(delta) > np.pi)),
                worst_bin=int(peak[0]), worst_frame=int(peak[1]))
