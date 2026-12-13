"""Native BPE codec used for training and checkpoint evaluation."""
from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path
from typing import Any, Callable


def _iter_true_bpe_special_tokens(tokenizer_json: Path | None) -> list[tuple[str, int]]:
    if tokenizer_json is None or not tokenizer_json.exists():
        return []
    try:
        doc = _load_json(tokenizer_json)
    except Exception:
        return []
    added = doc.get("added_tokens") if isinstance(doc, dict) else None
    if not isinstance(added, list):
        return []
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for row in added:
        if not isinstance(row, dict):
            continue
        if row.get("special") is not True:
            continue
        content = str(row.get("content") or "")
        tid = row.get("id")
        if not content or not isinstance(tid, int) or tid < 0:
            continue
        item = (content, int(tid))
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_true_bpe_runtime(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.ck_true_bpe_create.restype = ctypes.c_void_p
    lib.ck_true_bpe_free.argtypes = [ctypes.c_void_p]
    lib.ck_true_bpe_load_binary.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.ck_true_bpe_load_binary.restype = ctypes.c_int
    lib.ck_true_bpe_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.ck_true_bpe_encode.restype = ctypes.c_int
    lib.ck_true_bpe_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.ck_true_bpe_decode.restype = ctypes.c_int
    lib.ck_true_bpe_add_special_token.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.ck_true_bpe_add_special_token.restype = ctypes.c_int
    return lib


def _load_true_bpe_binary_artifacts(bin_dir: Path):
    meta_path = bin_dir / "tokenizer_meta.json"
    offsets_path = bin_dir / "vocab_offsets.bin"
    strings_path = bin_dir / "vocab_strings.bin"
    merges_path = bin_dir / "vocab_merges.bin"
    required = [meta_path, offsets_path, strings_path, merges_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError(
            "BPE binary artifacts missing. Expected files:\n  "
            + "\n  ".join(missing)
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vocab_size = int(meta.get("vocab_size") or 0)
    num_merges = int(meta.get("num_merges") or 0)
    if vocab_size <= 0:
        raise RuntimeError(f"Invalid vocab_size in {meta_path}: {vocab_size}")
    if num_merges < 0:
        raise RuntimeError(f"Invalid num_merges in {meta_path}: {num_merges}")

    offsets_b = offsets_path.read_bytes()
    merges_b = merges_path.read_bytes()
    strings_b = strings_path.read_bytes()

    expected_offsets_bytes = vocab_size * 4
    expected_merges_bytes = num_merges * 3 * 4
    if len(offsets_b) != expected_offsets_bytes:
        raise RuntimeError(
            f"Invalid offsets size in {offsets_path}: got {len(offsets_b)} bytes, "
            f"expected {expected_offsets_bytes}"
        )
    if len(merges_b) != expected_merges_bytes:
        raise RuntimeError(
            f"Invalid merges size in {merges_path}: got {len(merges_b)} bytes, "
            f"expected {expected_merges_bytes}"
        )

    offsets = list(struct.unpack("<" + ("i" * vocab_size), offsets_b))
    merges = list(struct.unpack("<" + ("i" * (num_merges * 3)), merges_b)) if num_merges > 0 else []

    offsets_arr = (ctypes.c_int32 * vocab_size)(*offsets)
    merges_arr = (ctypes.c_int32 * (num_merges * 3))(*merges)
    strings_buf = ctypes.create_string_buffer(strings_b + b"\x00")
    return vocab_size, num_merges, offsets_arr, merges_arr, strings_buf


class _TrueBPEHandle:
    def __init__(self, tokenizer_lib: Path, bin_dir: Path, tokenizer_json: Path | None = None):
        self.lib = _load_true_bpe_runtime(tokenizer_lib)
        self.bpe = self.lib.ck_true_bpe_create()
        if not self.bpe:
            raise RuntimeError("ck_true_bpe_create failed")
        self._closed = False

        (
            self.vocab_size,
            self.num_merges,
            self.offsets_arr,
            self.merges_arr,
            self.strings_buf,
        ) = _load_true_bpe_binary_artifacts(bin_dir)
        rc = self.lib.ck_true_bpe_load_binary(
            self.bpe,
            self.vocab_size,
            self.offsets_arr,
            ctypes.cast(self.strings_buf, ctypes.c_char_p),
            self.num_merges,
            self.merges_arr,
        )
        if rc != 0:
            self.close()
            raise RuntimeError(f"ck_true_bpe_load_binary failed rc={rc}")
        for content, tid in _iter_true_bpe_special_tokens(tokenizer_json):
            rc = int(self.lib.ck_true_bpe_add_special_token(self.bpe, content.encode("utf-8"), tid))
            if rc != 0:
                self.close()
                raise RuntimeError(f"ck_true_bpe_add_special_token failed rc={rc} token={content!r}")

    def close(self) -> None:
        if self._closed:
            return
        self.lib.ck_true_bpe_free(self.bpe)
        self._closed = True

    def __enter__(self) -> "_TrueBPEHandle":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def encode(self, text: str) -> list[int]:
        text_bytes = text.encode("utf-8")
        max_ids = max(256, len(text_bytes) * 8)
        out = (ctypes.c_int32 * max_ids)()
        n = int(self.lib.ck_true_bpe_encode(self.bpe, text_bytes, -1, out, max_ids))
        if n < 0:
            raise RuntimeError(f"ck_true_bpe_encode failed rc={n}")
        return [int(out[i]) for i in range(n)]

    def decode(self, ids: list[int]) -> str:
        if not ids:
            return ""
        ids_arr = (ctypes.c_int32 * len(ids))(*[int(v) for v in ids])
        cap = max(4096, len(ids) * 16 + 1024)
        for _ in range(8):
            out = ctypes.create_string_buffer(cap)
            n = int(self.lib.ck_true_bpe_decode(self.bpe, ids_arr, len(ids), out, cap))
            if n < 0:
                raise RuntimeError(f"ck_true_bpe_decode failed rc={n}")
            if n < cap - 1:
                return out.raw[:n].decode("utf-8", errors="replace")
            cap *= 2
        raise RuntimeError("ck_true_bpe_decode exceeded buffer growth limit")


def _encode_segment_with_bpe_fallback(handle: _TrueBPEHandle, seg: str, chunk_chars: int = 8192) -> list[int]:
    """Encode one segment with split fallback when runtime returns 0 ids."""
    if not seg:
        return []
    ids = handle.encode(seg)
    if len(ids) > 0:
        return ids
    if len(seg) <= 1:
        raise RuntimeError("BPE encoding produced 0 ids for non-empty 1-char segment.")

    # Split and retry to avoid dropping content on long/complex lines.
    step = max(1, min(int(chunk_chars), len(seg) // 2))
    out: list[int] = []
    for i in range(0, len(seg), step):
        chunk = seg[i : i + step]
        if not chunk:
            continue
        chunk_ids = handle.encode(chunk)
        if len(chunk_ids) > 0:
            out.extend(chunk_ids)
            continue
        if len(chunk) <= 1:
            raise RuntimeError("BPE encoding produced 0 ids for fallback chunk.")
        half = max(1, len(chunk) // 2)
        for j in range(0, len(chunk), half):
            piece = chunk[j : j + half]
            if not piece:
                continue
            piece_ids = handle.encode(piece)
            if len(piece_ids) == 0:
                raise RuntimeError(
                    f"BPE encoding produced 0 ids for fallback piece (len={len(piece)})."
                )
            out.extend(piece_ids)
    return out


def _encode_large_text_with_bpe_handle(handle: _TrueBPEHandle, text: str, chunk_chars: int = 8192) -> list[int]:
    """
    Encode long corpora robustly without silently dropping segments.

    Some tokenizer runtimes can return 0 ids for large single-buffer input.
    We preserve text content by splitlines(keepends=True) and retrying with
    progressively smaller chunks when needed.
    """
    if not text:
        return []
    out: list[int] = []
    segments = text.splitlines(keepends=True)
    if not segments:
        segments = [text]
    for seg in segments:
        if not seg:
            continue
        out.extend(_encode_segment_with_bpe_fallback(handle, seg, chunk_chars=chunk_chars))
    return out
