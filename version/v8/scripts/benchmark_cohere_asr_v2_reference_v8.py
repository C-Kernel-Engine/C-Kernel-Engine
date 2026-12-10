#!/usr/bin/env python3
"""Run the pinned official Cohere ASR v2 CPU path with retained provenance."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import time
from pathlib import Path

from capture_cohere_asr_v2_reference_v8 import (
    TRANSFORMERS_REVISION,
    identity,
    load_pcm16_mono,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--retain-scores", action="store_true")
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    total_started = time.perf_counter()
    waveform = load_pcm16_mono(args.audio)

    load_started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        use_kernels=False,
    ).eval()
    load_seconds = time.perf_counter() - load_started

    preprocessing_started = time.perf_counter()
    inputs = processor.apply_transcription_request(
        waveform,
        language=args.language,
        transcript_mode=args.transcript_mode,
    ).to(model.device, dtype=model.dtype)
    preprocessing_seconds = time.perf_counter() - preprocessing_started

    inference_started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_alignment_logits=True,
            output_scores=args.retain_scores,
        )
    inference_seconds = time.perf_counter() - inference_started

    alignment_started = time.perf_counter()
    decoded = processor.decode(
        generated.sequences,
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    alignment_error = None
    try:
        timestamps = processor.align_word_timestamps(
            decoded,
            generated.alignment_logits,
            inputs["attention_mask"],
            language=args.language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
    except ImportError as error:
        # Transcript and model timing remain valid when the optional torchaudio
        # postprocessor is absent. Keep that missing evidence explicit.
        timestamps = None
        alignment_error = str(error).strip()
    alignment_seconds = time.perf_counter() - alignment_started
    transcript = decoded[0] if isinstance(decoded, list) and len(decoded) == 1 else decoded
    word_output = timestamps[0] if isinstance(timestamps, list) and len(timestamps) == 1 else timestamps
    wall_seconds = time.perf_counter() - total_started
    score_top5 = []
    for step, scores in enumerate(generated.scores or ()):
        values, indices = torch.topk(scores.detach().float().cpu(), k=5, dim=-1)
        score_top5.append({
            "step": step,
            "ids": indices.tolist(),
            "values": values.tolist(),
        })
    audio_seconds = len(waveform) / 16_000.0
    report = {
        "schema": "cke.cohere_asr_v2.official_reference_benchmark.v1",
        "status": "pass",
        "scope": "Pinned official Transformers eager BF16 CPU reference",
        "model": identity(args.model / "model.safetensors"),
        "audio": identity(args.audio),
        "audio_seconds": audio_seconds,
        "request": {
            "language": args.language,
            "transcript_mode": args.transcript_mode,
            "max_new_tokens": args.max_new_tokens,
        },
        "chunk_index": inputs["audio_chunk_index"],
        "generated_token_ids": generated.sequences.detach().cpu().tolist(),
        "generated_score_top5": score_top5,
        "transcript": transcript,
        "word_timestamps": word_output,
        "word_timestamp_status": (
            "pass" if timestamps is not None else "not_tested_optional_torchaudio_missing"
        ),
        "word_timestamp_error": alignment_error,
        "timing": {
            "model_load_seconds": load_seconds,
            "preprocessing_seconds": preprocessing_seconds,
            "inference_seconds": inference_seconds,
            "alignment_seconds": alignment_seconds,
            "warm_pipeline_seconds": preprocessing_seconds + inference_seconds + alignment_seconds,
            "warm_audio_real_time_factor": (
                preprocessing_seconds + inference_seconds + alignment_seconds
            ) / audio_seconds,
            "wall_seconds_including_load": wall_seconds,
        },
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "reference": {
            "transformers_revision": TRANSFORMERS_REVISION,
            "transformers_version": transformers.__version__,
            "transformers_source": str(Path(transformers.__file__).resolve()),
            "torch_version": torch.__version__,
            "attention_backend": "eager",
            "dtype": "bfloat16",
            "threads": args.threads,
            "platform": platform.platform(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
