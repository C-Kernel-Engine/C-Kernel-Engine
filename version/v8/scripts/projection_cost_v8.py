"""Deterministic local forecasts for a fixed CPU execution regime."""
from math import isfinite
from statistics import median

from version.v8.scripts.performance_planner_v8 import runtime_gate


def widths(n, step):
    if (type(n) is not int or type(step) is not int or step < 1 or
            n <= 2*step or n+2*step > 16384):
        raise ValueError('invalid symmetric anchors')
    return (n-2*step, n+2*step, n-step, n+step)


def _medians(samples, engines):
    if set(samples) != set(engines):
        raise ValueError('incomplete engine comparison')
    for times in samples.values():
        if len(times) != 12 or any(type(t) not in (int, float) or not isfinite(t) or t <= 0 for t in times):
            raise ValueError('expected twelve positive finite timings')
    return {name: median(samples[name]) for name in engines}


def forecast(n, step, calibration, engines):
    """Fit fixed overhead plus marginal cost per column using disjoint symmetric pairs."""
    anchors = widths(n, step)
    if set(calibration) != set(anchors) or not engines or len(set(engines)) != len(engines):
        raise ValueError('wrong calibration scope')
    times = {w: _medians(calibration[w], engines) for w in anchors}
    result = {}
    for name in engines:
        outer, inner = [(times[a][name]+times[b][name])/2 for a, b in
                        (anchors[:2], anchors[2:])]
        # Symmetric interpolation cancels the first-order width term, retaining
        # fixed dispatch and activation packing. Nearer neighbors get twice the weight.
        estimate = (outer + 2*inner)/3
        spread = abs(outer-inner)/estimate
        jitter = max(abs(median(calibration[w][name][::2]) -
                         median(calibration[w][name][1::2]))/times[w][name] for w in anchors)
        result[name] = dict(seconds=estimate, disagreement=spread, jitter=jitter,
                            stable=max(spread, jitter) <= .05)
    return result


def evaluate(prediction, samples, verified, references):
    gate = runtime_gate(samples, verified, references)
    if verified is not True or not prediction:
        return dict(status='unverified', gate=gate)
    engines = ('cke', *references)
    actual = _medians(samples, engines)
    errors = {k: prediction[k]['seconds']/actual[k]-1 for k in engines}
    expected = prediction['cke']['seconds']/min(prediction[k]['seconds'] for k in references)
    ratio = actual['cke']/min(actual[k] for k in references)
    ratio_error = expected/ratio-1
    if not all(prediction[k]['stable'] for k in engines):
        status = 'unstable_calibration'
    elif max(abs(ratio_error), *map(abs, errors.values())) > .05:
        status = 'prediction_miss'
    elif (expected <= 1.05) != (ratio <= 1.05):
        status = 'threshold_crossing'
    else:
        status = 'accurate'
    return dict(status=status, gate=gate, errors=errors, ratio_error=ratio_error,
                predicted_ratio=expected, measured_ratio=ratio,
                qualified=status == 'accurate' and gate['status'] == 'within_5pct')


def session_errors(prediction, measured):
    actual = _medians(measured, ('prefill', 'decode4', 'total'))
    errors = {k: prediction[k]['seconds']/actual[k]-1 for k in actual}
    return dict(actual=actual, errors=errors,
                accurate=all(prediction[k]['stable'] and abs(errors[k]) <= .05 for k in actual))


def session_forecast(n, step, calibration, phases, alignment):
    """Keep prompt residues equal when estimating a tiled prefill.

    The inner pair still measures tail cost when only the outer pair has the
    target residue. Decode always uses one row. Detect changes in host load
    between the first and last halves, even when odd/even samples agree.
    """
    anchors = widths(n, step)
    if type(alignment) is not int or alignment <= 0 or (2*step) % alignment:
        raise ValueError('need two anchors with the target tile residue')
    result = forecast(n, step, calibration, phases)
    for name in phases:
        times = {w: calibration[w][name] for w in anchors}
        matched = anchors[:2] if step % alignment and name != 'decode4' else anchors
        row = result[name]
        if len(matched) == 2:
            estimate = sum(median(times[w]) for w in matched)/2
            row['seconds'] = estimate
            row['jitter'] = max(abs(median(times[w][::2])-median(times[w][1::2])) /
                                median(times[w]) for w in matched)
        row['matched'] = list(matched)
        row['drift'] = max(abs(median(times[w][:6])-median(times[w][6:])) /
                           median(times[w]) for w in matched)
        row['stable'] = max(row['drift'], row['jitter'], row['disagreement']) <= .05
    return result
