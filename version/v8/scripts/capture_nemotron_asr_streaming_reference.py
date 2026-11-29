"""Capture a pinned PyTorch streaming transcript and released RNNT scoring fixture."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import wave

import numpy as np


CHECKPOINT = "ebe59e5a817142986528bbbee5dba8db7b38ed50"
MODEL_SHA256 = "bddd8a7300826efd19cf7e01f1c7db8402bed6786fc4c7739632894f69c71473"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mel_chunks(torch, processor, pcm, lookahead):
    processor.set_num_lookahead_tokens(lookahead)
    features = processor(pcm, sampling_rate=16000, return_tensors="pt")["input_features"]
    first = processor.num_mel_frames_first_audio_chunk
    rest = processor.num_mel_frames_per_audio_chunk
    chunks = [features[:, :first]]
    for begin in range(first, features.shape[1], rest):
        chunks.append(features[:, begin:begin + rest])
    return [
        torch.nn.functional.pad(chunk, (0, 0, 0, (first if index == 0 else rest) - chunk.shape[1]))
        for index, chunk in enumerate(chunks)
    ]


def capture(checkpoint, audio, output):
    import torch
    import transformers
    from transformers import AutoProcessor, NemotronAsrStreamingForRNNT

    if digest(checkpoint / "model.safetensors") != MODEL_SHA256:
        raise ValueError("unexpected Nemotron ASR checkpoint hash")
    with wave.open(str(audio), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
            raise ValueError("reference audio must be mono 16 kHz PCM16")
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not 1 <= pcm.size <= 16000 * 30:
        raise ValueError("reference audio must contain at most 30 seconds")
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = NemotronAsrStreamingForRNNT.from_pretrained(checkpoint, local_files_only=True).eval()
    if model.config.hidden_act != "relu" or model.dtype != torch.float32:
        raise ValueError("unexpected release scoring contract")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "checkpoint": CHECKPOINT, "model_sha256": MODEL_SHA256, "audio_sha256": digest(audio),
        "samples": pcm.size, "torch": torch.__version__, "transformers": transformers.__version__,
        "streams": [],
    }
    with torch.inference_mode():
        for lookahead, silence in ((6, False), (1, False), (1, True), (6, False)):
            chunks = mel_chunks(torch, processor, np.zeros_like(pcm) if silence else pcm, lookahead)
            start = perf_counter()
            result = model.generate(input_features=(chunk for chunk in chunks),
                                    num_lookahead_tokens=lookahead, return_dict_in_generate=True)
            report["streams"].append({
                "lookahead": lookahead, "silence": silence, "chunk_frames": [c.shape[1] for c in chunks],
                "seconds": perf_counter() - start, "tokens": result.sequences.tolist(),
                "transcript": processor.batch_decode(result.sequences, skip_special_tokens=True),
            })

        first = mel_chunks(torch, processor, pcm, 6)[0]
        raw = model.encoder(input_features=first, use_cache=True, num_lookahead_tokens=6)
        acoustic = raw.last_hidden_state[0]
        prompt = torch.full((acoustic.shape[0], 1), model.config.blank_token_id, dtype=torch.int64)
        prediction = model.decoder(prompt)[:, 0]
        encoded = model.encoder_projector(acoustic)
        scores = model.joint(encoder_hidden_states=encoded, decoder_hidden_states=prediction)
        tensors = {"acoustic": acoustic.numpy(), "prediction": prediction.numpy(), "scores": scores.numpy()}
        weights = model.state_dict()
        for name in ("encoder_projector.weight", "encoder_projector.bias", "joint.head.weight", "joint.head.bias"):
            tensors[name] = weights[name].numpy()
    packet = output / "joint.npz"
    np.savez_compressed(packet, **tensors)
    report["joint_sha256"] = digest(packet)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "audio", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(capture(args.checkpoint, args.audio, args.output), indent=2))
