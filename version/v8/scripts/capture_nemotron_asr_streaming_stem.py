"""Capture native reference inputs and results at the first Nemotron acoustic stage."""

import argparse
from pathlib import Path
import wave

import numpy as np

from version.v8.scripts.capture_nemotron_asr_streaming_reference import MODEL_SHA256, digest


def capture(checkpoint, audio, output, *, complete=False):
    import torch
    from transformers import AutoProcessor, NemotronAsrStreamingForRNNT
    from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import (
        NemotronAsrStreamingEncoderCausalConvPaddingCache,
    )

    if digest(checkpoint / "model.safetensors") != MODEL_SHA256:
        raise ValueError("expected the pinned Nemotron streaming checkpoint")
    with wave.open(str(audio), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
            raise ValueError("reference audio must be mono 16 kHz PCM16")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = NemotronAsrStreamingForRNNT.from_pretrained(checkpoint, local_files_only=True).eval()
    stem, = (module for name, module in model.encoder.named_modules()
             if name.endswith(".conv_in") and getattr(module, "cache_key", None) == "subsampling.0")
    subsampling, = (module for module in model.encoder.modules() if getattr(module, "conv_in", None) is stem)
    packet = (
        {name: value.detach().numpy() for name, value in subsampling.state_dict().items()}
        if complete else {"weight": stem.weight.detach().numpy(), "bias": stem.bias.detach().numpy()}
    )
    with torch.inference_mode():
        for lookahead in (1, 6):
            processor.set_num_lookahead_tokens(lookahead)
            features = processor(pcm, sampling_rate=16000, return_tensors="pt")["input_features"]
            first = processor.num_mel_frames_first_audio_chunk
            rest = processor.num_mel_frames_per_audio_chunk
            if features.shape[1] < first + rest:
                raise ValueError("reference requires a complete first and continuation chunk")
            cache = NemotronAsrStreamingEncoderCausalConvPaddingCache()
            for index, rows in enumerate((features[:, :first], features[:, first:first + rest])):
                if complete:
                    key = f"lk{lookahead}_{index}"
                    packet[key + "_input"] = rows[0].numpy()
                    sites = (stem, *(layer.pointwise_conv for layer in subsampling.layers))
                    hooks = []
                    for level, site in enumerate(sites):
                        def keep(_module, _args, value, level=level):
                            packet[f"{key}_stage{level}"] = value[0].relu().numpy().copy()

                        hooks.append(site.register_forward_hook(keep))
                    try:
                        packet[key + "_projected"] = subsampling(rows, padding_cache=cache)[0].numpy()
                    finally:
                        for handle in hooks:
                            handle.remove()
                else:
                    packet[f"lk{lookahead}_x{index}"] = rows[0].numpy()
                    packet[f"lk{lookahead}_y{index}"] = stem(
                        rows.unsqueeze(1), padding_cache=cache,
                    ).relu()[0].numpy()
    with output.open("xb") as stream:
        np.savez(stream, **packet)
    return digest(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "audio", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--complete", action="store_true", help="capture all three subsampling stages")
    args = parser.parse_args()
    print(capture(args.checkpoint, args.audio, args.output, complete=args.complete))
