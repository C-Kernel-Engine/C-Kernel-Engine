"""Opt-in offline capture. Only load locally built, trusted CKE model libraries."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import struct


def capture(root):
    manifest = (root / "weights_manifest.json").read_bytes()
    info = json.loads(manifest)
    entries = {e["name"]: e for e in info["entries"]}
    model = root / "libmodel.so"
    weights = root / "weights.bump"
    lib = c.CDLL(str(model))
    lib.ck_model_get_token_buffer.restype = c.POINTER(c.c_int32)
    if lib.ck_model_init(os.fsencode(weights)) != 0:
        raise RuntimeError("CKE initialization failed")
    samples = []
    try:
        for text in ("Hello, world!", "<svg viewBox>", "Café · 東京", "def square(x):\n    return x*x"):
            raw = text.encode()
            n = lib.ck_model_encode_text(raw, len(raw))
            if not 0 < n <= 256:
                raise ValueError("native encoding failed")
            ids = lib.ck_model_get_token_buffer()[:n]
            out = c.create_string_buffer(4096)
            length = lib.ck_model_decode_tokens((c.c_int32 * n)(*ids), n, out, len(out))
            if not 0 < length < len(out):
                raise ValueError("native decoding failed")
            samples.append(dict(text=text, ids=ids, decoded=out.value.decode()))
    finally:
        lib.ck_model_free()

    # Embed just a preview of the stored pieces, including every example ID.
    count = info["vocab_size"]
    ids = set(range(min(count, 256)))
    ids.update(i for sample in samples for i in sample["ids"])
    ids.update(p["id"] for p in info["special_tokens"].get("gguf_pieces", []))
    offsets, strings = entries["vocab_offsets"], entries["vocab_strings"]
    rows = []
    with weights.open("rb") as src:
        for i in sorted(ids):
            if not 0 <= i < count or offsets["size"] != count * 4:
                raise ValueError("invalid vocabulary index")
            src.seek(offsets["file_offset"] + i * 4)
            start, = struct.unpack("<I", src.read(4))
            if start >= strings["size"]:
                raise ValueError("invalid piece offset")
            src.seek(strings["file_offset"] + start)
            raw, end, _ = src.read(min(4096, strings["size"] - start)).partition(b"\0")
            if not end:
                raise ValueError("unterminated piece")
            piece = raw.decode(errors="backslashreplace")
            rows.append(dict(id=i, piece=piece, bytes_hex=raw.hex(" "), byte_len=len(raw), char_len=len(piece)))
    return dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                runtime_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                samples=samples, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted-run", type=Path, required=True)
    root = parser.parse_args().trusted_run.resolve()
    result = capture(root)
    (root / "tokenizer_examples.json").write_text(json.dumps(result), encoding="utf-8")
