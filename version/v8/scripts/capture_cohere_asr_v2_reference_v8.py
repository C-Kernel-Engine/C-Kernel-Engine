#!/usr/bin/env python3
from __future__ import annotations

"""Capture a pinned Cohere ASR v2 CPU reference trajectory and X-Ray tensors."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
import wave
from pathlib import Path

import numpy as np


TRANSFORMERS_REVISION = "77033c98d2634dbf7dc48e982c780e12e42f8fd7"


def identity(path: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def load_pcm16_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2 or source.getframerate() != 16000:
            raise ValueError("reference fixture must be mono PCM16 WAV at 16 kHz")
        payload = source.readframes(source.getnframes())
    return np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0


def array(tensor):
    return tensor.detach().float().cpu().contiguous().numpy()


def first_tensor(value):
    if hasattr(value, "detach"):
        return value
    if isinstance(value, (tuple, list)):
        return next((item for item in value if hasattr(item, "detach")), None)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim", choices=["verbatim", "clean"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument(
        "--xray-layers", default="0",
        help="comma-separated encoder layer indices to retain, or 'all'",
    )
    args = parser.parse_args()
    source_config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    encoder_layers = int(source_config["encoder_config"]["num_hidden_layers"])
    if args.xray_layers == "all":
        xray_layers = set(range(encoder_layers))
    else:
        try:
            xray_layers = {int(value) for value in args.xray_layers.split(",")}
        except ValueError as exc:
            raise SystemExit(
                "--xray-layers must be comma-separated integers or 'all'"
            ) from exc
        if not xray_layers or min(xray_layers) < 0 or max(xray_layers) >= encoder_layers:
            raise SystemExit(
                f"--xray-layers must select layers within [0, {encoder_layers})"
            )

    import torch
    try:
        import torchaudio
    except ImportError:
        torchaudio = None
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as cohere_modeling

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    language = None if args.language == "auto" else args.language
    started = time.perf_counter()
    waveform = load_pcm16_mono(args.audio)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        local_files_only=True,
        attn_implementation="eager",
        dtype=torch.bfloat16,
        use_kernels=False,
    ).eval()
    inputs = processor.apply_transcription_request(
        waveform,
        language=language,
        transcript_mode=args.transcript_mode,
    ).to(model.device, dtype=model.dtype)

    module_outputs = {}
    hook_handles = []
    original_rope = cohere_modeling.apply_rotary_pos_emb
    rope_layer = 0

    def capture_rope(*rope_args, **rope_kwargs):
        nonlocal rope_layer
        query, key = original_rope(*rope_args, **rope_kwargs)
        if rope_layer in xray_layers:
            module_outputs[f"layers.{rope_layer}.self_attn.rope_q"] = array(query)
            module_outputs[f"layers.{rope_layer}.self_attn.rope_k"] = array(key)
        rope_layer += 1
        return query, key

    cohere_modeling.apply_rotary_pos_emb = capture_rope

    def capture_module(name):
        def hook(_module, _inputs, output):
            tensor = first_tensor(output)
            if tensor is not None:
                module_outputs[name] = array(tensor)
        return hook

    def capture_module_input(name):
        def hook(_module, inputs):
            tensor = first_tensor(inputs)
            if tensor is not None:
                module_outputs[name + ".input"] = array(tensor)
        return hook

    for name, module in model.model.encoder.named_modules():
        selected_layer = any(
            name == f"layers.{layer}" or name.startswith(f"layers.{layer}.")
            for layer in xray_layers
        )
        if name == "subsampler" or name.startswith("subsampler.") or selected_layer:
            hook_handles.append(module.register_forward_hook(capture_module(name)))
        if any(
            name == f"layers.{layer}.self_attn.o_proj" for layer in xray_layers
        ):
            hook_handles.append(module.register_forward_pre_hook(capture_module_input(name)))

    with torch.inference_mode():
        encoder_outputs = model.model.encoder(
            inputs["input_features"],
            attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
        )
        for handle in hook_handles:
            handle.remove()
        cohere_modeling.apply_rotary_pos_emb = original_rope
        encoder_module_outputs = dict(module_outputs)
        module_outputs.clear()
        bridge = model.model.multi_modal_projector(encoder_outputs.last_hidden_state)

        decoder_rope_layer = 0

        def capture_decoder_rope(*rope_args, **rope_kwargs):
            nonlocal decoder_rope_layer
            query, key = original_rope(*rope_args, **rope_kwargs)
            module_outputs[f"layers.{decoder_rope_layer}.self_attn.rope_q"] = array(query)
            module_outputs[f"layers.{decoder_rope_layer}.self_attn.rope_k"] = array(key)
            decoder_rope_layer += 1
            return query, key

        cohere_modeling.apply_rotary_pos_emb = capture_decoder_rope
        decoder_handles = []
        for name, module in model.model.decoder.named_modules():
            if name:
                decoder_handles.append(module.register_forward_hook(capture_module(name)))
            if name.endswith(("self_attn.o_proj", "encoder_attn.o_proj")):
                decoder_handles.append(module.register_forward_pre_hook(capture_module_input(name)))
        forced = model(
            decoder_input_ids=inputs["decoder_input_ids"],
            encoder_outputs=encoder_outputs,
            attention_mask=inputs["attention_mask"],
            use_cache=False,
        )
        for handle in decoder_handles:
            handle.remove()
        cohere_modeling.apply_rotary_pos_emb = original_rope
        decoder_module_outputs = dict(module_outputs)
        alignment = model.get_alignment_logits(
            encoder_outputs, inputs["input_features"], inputs["attention_mask"]
        )
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_alignment_logits=True,
        )

    sequences = generated.sequences.detach().cpu()
    decoded = processor.decode(
        sequences,
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    try:
        timestamps = processor.align_word_timestamps(
            decoded,
            generated.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        timestamp_status = "pass"
    except ImportError:
        timestamps = None
        timestamp_status = "not_tested_optional_torchaudio_missing"
    tensors: dict[str, np.ndarray] = {
        "input_features": array(inputs["input_features"]),
        "attention_mask": inputs["attention_mask"].detach().cpu().numpy(),
        "decoder_input_ids": inputs["decoder_input_ids"].detach().cpu().numpy(),
        "encoder_last_hidden_state": array(encoder_outputs.last_hidden_state),
        "encoder_attention_mask": encoder_outputs.attention_mask.detach().cpu().numpy(),
        "encoder_bridge": array(bridge),
        "forced_prompt_logits": array(forced.logits),
        "word_timestamp_logits": array(alignment.word_timestamp_logits),
        "word_boundary_logits": array(alignment.word_boundary_logits),
        "generated_sequences": sequences.numpy(),
    }
    for index, hidden in enumerate(encoder_outputs.hidden_states):
        if hidden is not None:
            tensors[f"encoder_hidden_{index:02d}"] = array(hidden)
    for name, value in encoder_module_outputs.items():
        tensors["encoder_module__" + name.replace(".", "__")] = value
    for name, value in decoder_module_outputs.items():
        tensors["decoder_module__" + name.replace(".", "__")] = value

    args.tensors.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.tensors.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez(temporary_path, **tensors)
        temporary_path.replace(args.tensors)
    finally:
        temporary_path.unlink(missing_ok=True)

    report = {
        "schema": "cke.cohere_asr_v2.reference.v1",
        "status": "pass",
        "scope": "Pinned PyTorch eager CPU oracle; not CKE execution.",
        "reference": {
            "transformers_revision": TRANSFORMERS_REVISION,
            "transformers_version": transformers.__version__,
            "transformers_source": str(Path(transformers.__file__).resolve()),
            "torch_version": torch.__version__,
            "torchaudio_version": torchaudio.__version__ if torchaudio is not None else None,
            "attention_backend": "eager",
            "transformers_kernels": False,
            "dtype": "bfloat16",
            "threads": args.threads,
            "platform": platform.platform(),
        },
        "model": identity(args.model / "model.safetensors"),
        "config": identity(args.model / "config.json"),
        "audio": identity(args.audio),
        "request": {
            "language": args.language,
            "resolved_language": language,
            "transcript_mode": args.transcript_mode,
            "max_new_tokens": args.max_new_tokens,
        },
        "shapes": {name: list(value.shape) for name, value in tensors.items()},
        "finite": {name: bool(np.isfinite(value).all()) for name, value in tensors.items() if value.dtype.kind == "f"},
        "generated_token_ids": sequences.tolist(),
        "transcript": decoded,
        "word_timestamps": timestamps,
        "word_timestamp_status": timestamp_status,
        "tensor_artifact": identity(args.tensors),
        "wall_seconds": time.perf_counter() - started,
        "pid": os.getpid(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    temporary_report = args.output.with_name(args.output.name + ".tmp")
    temporary_report.write_text(encoded, encoding="utf-8")
    temporary_report.replace(args.output)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
