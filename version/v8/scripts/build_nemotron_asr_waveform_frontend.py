"""Compile the released Nemotron PCM-to-log-mel frontend through mapped C."""

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


RATE, HOP, FFT, WINDOW, MEL_BINS = 16000, 160, 512, 400, 128


def build_frontend(samples, *, mask_final=False):
    if type(samples) is not int or not HOP <= samples <= RATE * 30:
        raise ValueError("frontend expects 10 ms to 30 s of mono 16 kHz audio")
    frames, bins = samples // HOP + 1, FFT // 2 + 1
    shape = {"pcm": [samples], "preemphasized": [samples], "window": [WINDOW], "unused_window": [FFT],
             "cosine": [bins, FFT], "sine": [bins, FFT], "power": [frames, bins],
             "mel_filters": [MEL_BINS, bins], "output": [frames, MEL_BINS]}
    if mask_final:
        shape["log_mel"] = [frames - 1, MEL_BINS]
    graph = projection_graph(frames, MEL_BINS, MEL_BINS)
    graph["name"] = "nemotron_asr_waveform_frontend"
    graph["native_entry"]["function"] = "ck_nemotron_asr_waveform_frontend"
    graph["activation_buffers"] = {name: {"shape": extent} for name, extent in shape.items()}
    graph["activation_bindings"] = {name: name for name in shape}

    def op(name, kind, provider, inputs, outputs, **params):
        return {"id": name, "op": kind, "kernel": provider, "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": outputs}, "params": params}

    graph["block_types"]["block"]["body"]["ops"] = [
        op("preemphasis", "audio_preemphasis", "audio_preemphasis_f32", {"input": "external:pcm"},
           {"output": "preemphasized"}, frames=samples, preemphasis_coefficient=0.97),
        op("hann", "audio_hann_window", "audio_hann_window_f32", {},
           {"window": "window"}, frames=WINDOW, periodic=0),
        op("tables", "audio_stft_tables", "audio_stft_precompute_tables_fp64_phase_f32", {},
           {"window": "unused_window", "cos_table": "cosine", "sin_table": "sine"}, n_fft=FFT),
        op("stft", "audio_stft", "audio_stft_power_centered_window_f32",
           {"samples": "preemphasized", "window": "window", "cos_table": "cosine", "sin_table": "sine"},
           {"power": "power"}, n_samples=samples, window_length=WINDOW, n_fft=FFT,
           hop_length=HOP, reflect_padding=0, n_frames=frames),
        op("slaney", "audio_mel_filters", "audio_whisper_mel_filters_slaney_f32", {},
           {"mel_filters": "mel_filters"}, sample_rate=RATE, n_fft=FFT, n_mels=MEL_BINS),
        op("log_mel", "audio_log_mel", "audio_log_mel_time_major_f32",
           {"power": "power", "mel_filters": "mel_filters"}, {"log_mel": "log_mel" if mask_final else "output"},
           frames=frames - int(mask_final), bins=bins, channels=MEL_BINS, log_epsilon=2.0 ** -24),
    ]
    if mask_final:
        valid, capacity = (frames - 1) * MEL_BINS, frames * MEL_BINS
        # The final centered frame is invalid. Copy only the valid, contiguous
        # mel prefix and let the mapped padding operation zero the last row.
        graph["block_types"]["block"]["body"]["ops"].append(
            op("mask_tail", "tensor_channel_copy", "tensor_channel_copy_f32_checked",
               {"a": "log_mel"}, {"output": "output"},
               a_n=valid, width=valid, output_n=capacity, target=capacity, repeat=1))
    config = {"num_layers": 1, "embed_dim": MEL_BINS, "intermediate_size": MEL_BINS,
              "num_heads": 1, "num_kv_heads": 1, "head_dim": MEL_BINS,
              "context_length": frames, "max_seq_len": frames}
    return graph, config


def extract_features(folder, pcm):
    if pcm.dtype != np.float32 or pcm.ndim != 1 or not np.isfinite(pcm).all():
        raise ValueError("expected finite mono FP32 normalized PCM")
    graph, config = build_frontend(len(pcm), mask_final=True)
    run, arena, view, _ = compile_checked_weight_graph(folder, graph, {}, {}, source_config=config)
    view("pcm")[:] = pcm
    status = run(arena, len(arena))
    if status:
        raise RuntimeError(f"native waveform frontend rejected PCM ({status})")
    return view("output").copy()
