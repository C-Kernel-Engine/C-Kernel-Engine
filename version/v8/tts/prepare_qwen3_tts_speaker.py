#!/usr/bin/env python3
"""Prepare a local Base x-vector for qwen3_tts_pinned_session.py."""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from version.v8.tts.capture_qwen3_tts_customvoice_oracle import verify_model_dir, verify_reference_code
from version.v8.tts.qwen3_tts_base_prompt import check_speaker


SAMPLE_RATE = 24_000
MAX_REFERENCE_SECONDS = 30


def read_reference(path):
    """Decode the documented mono PCM16/24 kHz input before loading weights."""
    try:
        with wave.open(str(path), "rb") as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError("expected a mono 24 kHz PCM16 WAV")
            frames = reader.getnframes()
            if not SAMPLE_RATE <= frames <= SAMPLE_RATE * MAX_REFERENCE_SECONDS:
                raise ValueError("select a 1–30 second excerpt of the reference recording")
            raw = reader.readframes(frames)
    except (EOFError, wave.Error) as error:
        raise ValueError("invalid PCM WAV") from error
    if len(raw) != frames * 2:
        raise ValueError("truncated WAV")
    pcm = np.frombuffer(raw, dtype="<i2")
    if pcm.min() == pcm.max():
        raise ValueError("recording has no varying signal")
    return pcm.astype(np.float32) / 32768, SAMPLE_RATE


def save_speaker(path, vector):
    vector = check_speaker(vector)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.save(stream, vector, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference-wav", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference_wav.resolve() == args.output.resolve() or args.output.suffix != ".npy":
        parser.error("choose a separate .npy output file")
    try:
        audio = read_reference(args.reference_wav)
        verify_model_dir(args.model_dir, base=True)
        import torch
        import qwen_tts
        from qwen_tts import Qwen3TTSModel
        verify_reference_code(Path(qwen_tts.__file__).resolve().parent)
        torch.set_num_threads(max(1, int(os.environ.get("CKE_QWEN3_TTS_TORCH_THREADS", "4"))))
        model = Qwen3TTSModel.from_pretrained(str(args.model_dir), device_map="cpu",
                                              dtype=torch.float32, attn_implementation="eager")
        with torch.inference_mode():
            item, = model.create_voice_clone_prompt(ref_audio=audio, x_vector_only_mode=True)
            vector = item.ref_spk_embedding.detach().cpu().float().numpy().flatten()
        save_speaker(args.output, vector)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Prepared FP32 speaker vector using the Qwen Base publisher encoder.")


if __name__ == "__main__":
    main()
