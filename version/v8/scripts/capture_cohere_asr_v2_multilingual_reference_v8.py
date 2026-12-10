#!/usr/bin/env python3
"""Capture pinned official BF16 multilingual Cohere ASR v2 trajectories."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cohere_asr_v2_alignment_v8 import AlignmentTokenizer, align_words
from capture_cohere_asr_v2_reference_v8 import (
    TRANSFORMERS_REVISION,
    identity,
    load_pcm16_mono,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, local_files_only=True, attn_implementation="eager",
        dtype=torch.bfloat16, use_kernels=False,
    ).eval()
    tokenizer = AlignmentTokenizer(args.model)
    catalog = json.loads(args.samples.read_text(encoding="utf-8"))
    selected = {}
    for sample in catalog["samples"]:
        selected.setdefault(sample["language"], sample)
    cases = []
    started = time.perf_counter()
    for language, sample in sorted(selected.items()):
        audio_path = args.audio_root / Path(sample["audio"]).name
        waveform = load_pcm16_mono(audio_path)
        for mode in ("verbatim", "clean"):
            case_started = time.perf_counter()
            inputs = processor.apply_transcription_request(
                waveform, language=language, transcript_mode=mode,
            ).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    do_sample=False, num_beams=1,
                    return_alignment_logits=True,
                    output_scores=True,
                )
            decoded = processor.decode(
                generated.sequences, skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            text = decoded[0] if isinstance(decoded, list) else decoded
            alignment_logits = generated.alignment_logits
            timestamp = alignment_logits.word_timestamp_logits[0].detach().float().cpu().numpy()
            boundary = alignment_logits.word_boundary_logits[0].detach().float().cpu().numpy()
            valid_frames = int(inputs["attention_mask"][0].sum().item())
            aligned = align_words(
                text, timestamp, boundary, valid_frames, tokenizer,
                language=language,
            )
            score_top5 = []
            for score in generated.scores:
                values, ids = torch.topk(score[0].float(), k=5)
                if not torch.isfinite(values).all():
                    raise ValueError(
                        f"non-finite generation score for {sample['sample_id']} {mode}"
                    )
                score_top5.append({
                    "ids": ids.detach().cpu().tolist(),
                    "values": values.detach().cpu().tolist(),
                })
            cases.append({
                "sample_id": sample["sample_id"],
                "language": language,
                "transcript_mode": mode,
                "audio": identity(audio_path),
                "prompt_ids": inputs["decoder_input_ids"][0].detach().cpu().tolist(),
                "generated_token_ids": generated.sequences[0].detach().cpu().tolist(),
                "generated_score_top5": score_top5,
                "transcript": text,
                "alignment": aligned,
                "wall_seconds": time.perf_counter() - case_started,
            })
    report = {
        "schema": "cke.cohere_asr_v2.multilingual_reference.v1",
        "status": "pass",
        "scope": "Pinned official Transformers eager BF16 CPU trajectories",
        "reference": {
            "transformers_revision": TRANSFORMERS_REVISION,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "dtype": "bfloat16",
            "attention_backend": "eager",
            "threads": args.threads,
        },
        "model": identity(args.model / "model.safetensors"),
        "samples": identity(args.samples),
        "cases": cases,
        "wall_seconds": time.perf_counter() - started,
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
