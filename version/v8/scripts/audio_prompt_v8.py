"""Compile a processor prompt into native decoder input IDs."""
import json
from pathlib import Path


def build_prompt_ids(
    model_dir: Path, language: str | None, transcript_mode: str
) -> list[int]:
    processor = json.loads(
        (model_dir / "processor_config.json").read_text(encoding="utf-8")
    )
    tokenizer = json.loads(
        (model_dir / "tokenizer.json").read_text(encoding="utf-8")
    )
    slots = processor.get("prompt_slots", {})
    language_slot = slots.get("language", {})
    mode_slot = slots.get("transcript_mode", {})
    selected_language = language if language is not None else language_slot.get("auto")
    if language is not None and language not in language_slot.get("values", []):
        raise ValueError(f"unsupported audio language: {language}")
    if transcript_mode not in mode_slot.get("values", []):
        raise ValueError(f"unsupported audio transcript mode: {transcript_mode}")
    substitutions = {
        "language": selected_language,
        "transcript_mode": transcript_mode,
    }
    pieces = [str(piece).format(**substitutions) for piece in processor["prompt_template"]]
    vocab = dict(tokenizer.get("model", {}).get("vocab", {}))
    vocab.update({
        str(item["content"]): int(item["id"])
        for item in tokenizer.get("added_tokens", [])
    })
    missing = [piece for piece in pieces if piece not in vocab]
    if missing:
        raise ValueError(f"prompt tokens absent from tokenizer: {missing}")
    return [int(vocab[piece]) for piece in pieces]
