"""Declare a checked PCM-to-raw-mel circuit with a supplied filterbank."""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph


def build_raw_log_mel(samples, padded, window, fft, hop, channels, *, coefficient, epsilon):
    if (any(type(x) is not int for x in (samples, padded, window, fft, hop, channels))
            or not 2 <= samples <= padded <= 1048576 or not 2 <= window <= fft <= 4096
            or fft % 2 or not 32 <= hop <= fft or not 1 <= channels <= 512):
        raise ValueError("unsupported raw mel geometry")
    bins = fft // 2 + 1
    frames = samples // hop + 1
    output_elements = frames * channels
    work = 2 * padded + fft + 2 * bins * fft + (padded // hop + 1) * bins + output_elements
    g = Graph("raw_log_mel", frames, channels, 1, channels)
    g.buffers["input"] = {"shape": [samples]}
    g.op("log_mel", "audio_raw_log_mel_checked", "audio_raw_log_mel_left_checked_f32",
         {"pcm": "external:input"}, channels, {
             "pcm_elements": samples, "filter_elements": channels * bins,
             "output_elements": output_elements, "work_elements": work,
             "samples": samples, "padded_samples": padded, "window_samples": window,
             "fft": fft, "hop": hop, "channels": channels, "frames": frames,
         }, refs={"filters": "mel_filterbank"}, S=samples, P=padded, L=window,
         F=fft, H=hop, B=bins, C=channels, R=frames, W=work,
         coefficient=coefficient, epsilon=epsilon)
    return g.finish().circuit, {"mel_filterbank": ([channels, bins], "F32")}
