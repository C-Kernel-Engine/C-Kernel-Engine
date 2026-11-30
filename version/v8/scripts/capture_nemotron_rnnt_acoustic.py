"""Capture the released streaming encoder rows and complete RNNT event order."""

import argparse
import json
from pathlib import Path
import wave

import numpy as np

from version.v8.scripts.capture_nemotron_asr_streaming_reference import MODEL_SHA256, digest, mel_chunks


def capture(checkpoint, audio, output):
    import torch
    from transformers import AutoProcessor, NemotronAsrStreamingForRNNT

    if digest(checkpoint / "model.safetensors") != MODEL_SHA256:
        raise ValueError("unexpected Nemotron ASR checkpoint hash")
    with wave.open(str(audio), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
            raise ValueError("reference audio must be mono 16 kHz PCM16")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = NemotronAsrStreamingForRNNT.from_pretrained(checkpoint, local_files_only=True).eval()
    data, cases = {}, {}
    with torch.inference_mode():
        for lookahead, silence in ((6, False), (1, False), (1, True)):
            chunks = mel_chunks(torch, processor, np.zeros_like(pcm) if silence else pcm, lookahead)
            captured = []

            def hook(_module, _args, result):
                captured.append(result.last_hidden_state[0].numpy().copy())

            handle = model.encoder.register_forward_hook(hook)
            try:
                result = model.generate(input_features=(chunk for chunk in chunks),
                                        num_lookahead_tokens=lookahead, return_dict_in_generate=True)
            finally:
                handle.remove()
            key = f"lk{lookahead}" + ("_silence" if silence else "")
            data[key + "_acoustic"] = np.concatenate(captured)
            data[key + "_events"] = result.sequences.numpy().reshape(-1).astype(np.int32)
            data[key + "_chunk_sizes"] = np.asarray([len(chunk) for chunk in captured], dtype=np.int32)
            cases[key] = {
                "frames": len(data[key + "_acoustic"]), "events": data[key + "_events"].size,
                "text": processor.batch_decode(result.sequences, skip_special_tokens=True)[0],
            }
    for name, value in model.state_dict().items():
        if name.startswith(("decoder.", "encoder_projector.", "joint.")):
            data[name] = value.numpy()
    with output.open("xb") as stream:
        np.savez(stream, **data)
    return {"fixture_sha256": digest(output), "audio_sha256": digest(audio), "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "audio", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(capture(args.checkpoint, args.audio, args.output), indent=2))
