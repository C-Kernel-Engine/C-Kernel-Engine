"""Author a pinned WordPiece embedding package for the shared native worker."""
import argparse
import json
from pathlib import Path

from version.v8.scripts.compile_worker_v8 import compile_worker, sha
from version.v8.scripts.embedding_profiles_v8 import PROFILES, compile_profile


def vocabulary(tokenizer):
    model = tokenizer["model"]
    vocab = model["vocab"]
    normalizer = tokenizer["normalizer"]
    post = tokenizer["post_processor"]
    specials = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
    if (model.get("type", "WordPiece") != "WordPiece" or model["unk_token"] != "[UNK]"
            or model["continuing_subword_prefix"] != "##" or model["max_input_chars_per_word"] != 100
            or tokenizer["pre_tokenizer"] != {"type": "BertPreTokenizer"}
            or normalizer != dict(type="BertNormalizer", clean_text=True, lowercase=True,
                                  handle_chinese_chars=True, strip_accents=None)
            or post["type"] != "TemplateProcessing" or post["single"] != [
                {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": "[SEP]", "type_id": 0}}]
            or vocab.get("[PAD]") != 0
            or any(post["special_tokens"][s]["ids"] != [vocab[s]] for s in ("[CLS]", "[SEP]"))
            or tokenizer["added_tokens"] != [
                dict(id=vocab[s], content=s, special=True, single_word=False, lstrip=False,
                     rstrip=False, normalized=False) for s in specials]):
        raise ValueError("unsupported WordPiece profile")
    words = sorted(vocab, key=vocab.get)
    if any(vocab[w] != i or not w or any(ch in w for ch in "\r\n\0") for i, w in enumerate(words)):
        raise ValueError("invalid WordPiece vocabulary")
    return words


def build_package(name, checkpoint, package, tokens, batch, storage="BF16"):
    if not (2 <= tokens <= 512 and 1 <= batch <= 32):
        raise ValueError("invalid serving capacity")
    words = vocabulary(json.loads((checkpoint / "tokenizer.json").read_text()))
    if len(words) != json.loads((checkpoint / "config.json").read_text())["vocab_size"]:
        raise ValueError("vocabulary size mismatch")
    service = dict(family="embedding", schema="cke.embedding.capabilities.v1",
                   provider="wordpiece_embeddings", media="application/json",
                   post="/v1/embeddings", max_bytes=65536)
    _, arena, _, _ = compile_profile(name, package, checkpoint, tokens, batch=batch,
                                     projection_dtype=storage, serving=service)
    (package / "vocab.txt").write_text("\n".join(words) + "\n", encoding="utf8")
    with (package / "arena.bin").open("wb") as output:
        output.write(arena)
    files = ["arena.bin", "vocab.txt", "generated.so", "layout.json", "circuit.json", "profile.json"]
    (package / "embedding.json").write_text(json.dumps({k: sha(package / k) for k in files}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    for arg in ("checkpoint", "package", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--storage", choices=["BF16", "F32"], default="BF16")
    parser.add_argument("--host", type=Path, default=Path("build/ck-host-v8"))
    args = parser.parse_args()
    build_package(args.profile, args.checkpoint, args.package, args.tokens, args.batch, args.storage)
    compile_worker(args.package, args.out, args.host, False)
