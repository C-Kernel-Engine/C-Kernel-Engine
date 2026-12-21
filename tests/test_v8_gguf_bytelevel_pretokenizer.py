"""GGUF-declared byte-level token boundaries used by generated serving."""

from __future__ import annotations

import ctypes
import sys
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v8/scripts"))

import build_ir_v8  # type: ignore
import convert_gguf_to_bump_v8 as converter  # type: ignore


class Config(ctypes.Structure):
    _fields_ = [
        ("add_bos", ctypes.c_bool),
        ("add_eos", ctypes.c_bool),
        ("byte_fallback", ctypes.c_bool),
        ("space_prefix_style", ctypes.c_int),
        ("pretokenizer", ctypes.c_int),
    ]


def test_gguf_tag_selects_declared_generated_policy() -> None:
    assert converter._GGUF_PRETOKENIZER_KEY in converter._GGUF_TOKENIZER_METADATA_KEYS
    assert converter._gguf_pretokenizer_profile({"tokenizer.ggml.pre": "command-r"}) == "bytelevel_simple"
    assert converter._gguf_pretokenizer_profile({"tokenizer.ggml.pre": "other"}) is None
    generated = build_ir_v8._generate_tokenizer_c_code(
        "bpe", vocab_size=4, num_merges=1,
        tokenizer_contract={"tokenizer_type": "bpe", "pretokenizer": "bytelevel_simple"},
    )
    assert "cfg.pretokenizer = CK_BPE_PRETOKENIZER_BYTELEVEL_SIMPLE;" in generated["init"]


def test_unknown_declared_profile_cannot_fall_back_to_gpt2() -> None:

    with pytest.raises(ValueError, match="unsupported BPE pretokenizer"):
        build_ir_v8._generate_tokenizer_c_code(
            "bpe", vocab_size=4, num_merges=1,
            tokenizer_contract={"tokenizer_type": "bpe", "pretokenizer": "unknown"},
        )


def test_native_newline_boundaries_differ_from_gpt2() -> None:
    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT,
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(ROOT / "build/libckernel_tokenizer.so"))
    lib.ck_true_bpe_create.restype = ctypes.c_void_p
    lib.ck_true_bpe_free.argtypes = [ctypes.c_void_p]
    lib.ck_true_bpe_load_binary.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
    ]
    lib.ck_true_bpe_set_config.argtypes = [ctypes.c_void_p, ctypes.POINTER(Config)]
    lib.ck_true_bpe_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    vocab = ["A", "B", "Ċ", "ĊĊ", "ĉ", "Ċĉ", "Ġ", "ĠĠ", "1", "11", "111", "1111"]
    blob = b"".join(token.encode() + b"\0" for token in vocab)
    offsets = []
    next_offset = 0
    for token in vocab:
        offsets.append(next_offset)
        next_offset += len(token.encode()) + 1

    def encode(profile: int, prompt: str) -> list[int]:
        handle = lib.ck_true_bpe_create()
        assert handle
        try:
            merges = (ctypes.c_int32 * 18)(2, 2, 3, 2, 4, 5, 6, 6, 7, 8, 8, 9, 9, 8, 10, 9, 9, 11)
            assert lib.ck_true_bpe_load_binary(
                handle, len(vocab), (ctypes.c_int32 * len(vocab))(*offsets),
                blob, 6, merges,
            ) == 0
            lib.ck_true_bpe_set_config(handle, ctypes.byref(Config(False, False, True, 1, profile)))
            prompt_bytes = prompt.encode()
            ids = (ctypes.c_int32 * 32)()
            count = lib.ck_true_bpe_encode(handle, prompt_bytes, len(prompt_bytes), ids, len(ids))
            assert count > 0
            return list(ids[:count])
        finally:
            lib.ck_true_bpe_free(handle)

    assert encode(0, "A\n\nB") == [0, 3, 1]
    assert encode(2, "A\n\nB") == [0, 2, 2, 1]
    assert encode(2, "A\n\n\nB") == [0, 3, 2, 1]
    assert encode(2, "A\n\t B") == [0, 5, 6, 1]
    assert encode(2, "A  1") == [0, 7, 8]
    assert encode(3, " 1111") == [6, 10, 8]
    assert encode(3, "1111") == [10, 8]
    assert encode(0, "1111") == [8, 8, 8, 8]


def test_added_tokens_preserve_longest_match_and_updates_after_growth():
    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT,
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(ROOT / "build/libckernel_tokenizer.so"))
    lib.ck_true_bpe_create.restype = ctypes.c_void_p
    lib.ck_true_bpe_free.argtypes = [ctypes.c_void_p]
    lib.ck_true_bpe_add_special_token.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.ck_true_bpe_encode.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    handle = lib.ck_true_bpe_create()
    assert handle
    try:
        # Out-of-order insertions cross allocation boundaries and shift later byte ranges.
        entries = [("世界".encode(), 1), (b"<", 2), (b"<svg", 3), (b"<svg>", 4),
                   (b"1234", 5), (b"12", 6), (b" xmlns=", 7), (b"\xff", 8)]
        for text, token in entries + [(bytes([i])+b"!", i+100) for i in range(255, 0, -1)]:
            assert lib.ck_true_bpe_add_special_token(handle, text, token) == 0
        assert lib.ck_true_bpe_add_special_token(handle, b"<svg", 42) == 0
        prompt = b"<svg>123412" + "世界".encode() + b"\xff<svg xmlns=<"
        out = (ctypes.c_int32 * 8)()
        assert lib.ck_true_bpe_encode(handle, prompt, len(prompt), out, 8) == 8
        assert list(out) == [4, 5, 6, 1, 8, 42, 7, 2]
        assert lib.ck_true_bpe_encode(handle, prompt, len(prompt), out, 7) == -1
    finally:
        lib.ck_true_bpe_free(handle)


def test_unlimited_svg_added_tokens():
    """Optional full vocabulary comparison with the publisher tokenizer."""
    import hashlib
    import json
    import os
    import statistics
    import timeit

    checkpoint = os.environ.get("CK_UNLIMITED_SVG_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_SVG_CHECKPOINT to compare the SVG tokenizer")
    from tokenizers import Tokenizer

    path = Path(checkpoint) / "tokenizer.json"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad"
    reference = Tokenizer.from_file(str(path))
    if hasattr(reference, "compile"):
        reference = reference.compile()
    spec = json.loads(data)
    model = spec["model"]
    vocab = model["vocab"]
    blob, offsets = bytearray(), []
    for i, key in enumerate(sorted(vocab, key=vocab.get)):
        assert vocab[key] == i
        offsets.append(len(blob))
        blob.extend(key.encode() + b"\0")
    merges = [idx for a, b in model["merges"] for idx in (vocab[a], vocab[b], vocab[a+b])]

    def array(values):
        return (ctypes.c_int32 * len(values))(*values)

    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT, check=True, capture_output=True)
    lib = ctypes.CDLL(str(ROOT / "build/libckernel_tokenizer.so"))
    lib.ck_true_bpe_create.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(lib.ck_true_bpe_create())
    assert handle
    try:
        assert lib.ck_true_bpe_load_binary(handle, len(vocab), array(offsets), bytes(blob),
                                           len(merges)//3, array(merges)) == 0
        for entry in spec["added_tokens"]:
            assert lib.ck_true_bpe_add_special_token(handle, entry["content"].encode(), entry["id"]) == 0
        lib.ck_true_bpe_set_config(handle, ctypes.byref(Config(False, False, True, 1, 1)))
        diagram = (ROOT / "docs/site/assets/batch2-decode-loop-v8.svg").read_text()
        for text in (" SVG:", "123456789", "Résumé 世界 文本 🧠 CK-42\n\t", diagram):
            encoded = text.encode()
            result = (ctypes.c_int32 * (len(encoded)+1))()

            def encode():
                return lib.ck_true_bpe_encode(handle, encoded, len(encoded), result, len(result))

            n = encode()
            assert n > 0 and result[:n] == reference.encode(text, add_special_tokens=False).ids
            samples = timeit.repeat(encode, number=3, repeat=7)
            print(f"{n} tokens, median {statistics.median(samples)*1e6/3:.2f} us per native encode")
    finally:
        lib.ck_true_bpe_free(handle)


def test_bpe_chunk_lifetime_across_merges_and_unknown_bytes():
    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT,
                   check=True, capture_output=True)
    lib = ctypes.CDLL(str(ROOT / "build/libckernel_tokenizer.so"))
    lib.ck_true_bpe_create.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(lib.ck_true_bpe_create())
    assert handle.value
    try:
        for i, piece in enumerate((b"a", b"b", b"c", b"abc", b"<0x78>", b"<0x79>")):
            assert lib.ck_true_bpe_add_token(handle, piece, i, ctypes.c_float(0)) == 0
        # ID 10 has no vocabulary string. The next merge consumes it by ID.
        assert lib.ck_true_bpe_add_merge(handle, 0, 1, 10, 0) == 0
        assert lib.ck_true_bpe_add_merge(handle, 10, 2, 3, 1) == 0
        lib.ck_true_bpe_set_config(handle, ctypes.byref(Config(False, False, True, 3, 0)))
        data = b"xabcyabcx"
        out = (ctypes.c_int32 * 5)()
        assert lib.ck_true_bpe_encode(handle, data, len(data), out, 4) == -1
        assert lib.ck_true_bpe_encode(handle, data, len(data), out, 5) == 5
        assert list(out) == [4, 3, 5, 3, 4]
    finally:
        lib.ck_true_bpe_free(handle)


def test_byte_spans_before_mapping_and_guarded_capacity():
    """Publisher splits belong to the original UTF-8, before byte expansion."""
    from version.v8.scripts.true_bpe_v8 import _Config, _library

    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT, check=True)
    lib = _library()
    handle = lib.ck_true_bpe_create()
    assert handle
    try:
        lib.ck_true_bpe_set_config(handle, ctypes.byref(_Config(False, False, True, 1, 0)))
        for i, token in enumerate(["Ã", "ľ", "b", "Ãľ", "Ãľb"]):
            assert lib.ck_true_bpe_add_token(handle, token.encode(), i, 0) == 0
        assert lib.ck_true_bpe_add_merge(handle, 0, 1, 3, 0) == 0
        assert lib.ck_true_bpe_add_merge(handle, 3, 2, 4, 1) == 0

        def run(ends, limit=3):
            ids = (ctypes.c_int32 * 3)()
            n = lib.ck_true_bpe_encode_byte_spans(
                handle, "Üb".encode(), 3, (ctypes.c_int32 * len(ends))(*ends),
                len(ends), ids, limit)
            return n if n < 0 else list(ids[:n])

        assert run([3]) == [4]
        assert run([2, 3]) == [3, 2]
        assert run([2, 3], 1) == -1
        for ends in ([], [1, 3], [2], [2, 2, 3], [4, 3], [-1, 3]):
            assert run(ends) == -1
    finally:
        lib.ck_true_bpe_free(handle)


def test_native_case_split_before_mapping():
    """Üb must merge, bÜ and adjacent digits must stay separate."""
    from version.v8.scripts.true_bpe_v8 import _Config, _library

    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT, check=True)
    lib = _library()
    h = lib.ck_true_bpe_create()
    assert h
    try:
        lib.ck_true_bpe_set_config(h, ctypes.byref(_Config(False, False, True, 1, lib.ck_true_bpe_case_split_policy())))
        for i, s in enumerate(["Ã", "ľ", "b", "Ãľ", "Ãľb", "bÃľ", "1", "11", "<s>"]):
            assert lib.ck_true_bpe_add_token(h, s.encode(), i, 0) == 0
        for rank, pair in enumerate([(0, 1, 3), (3, 2, 4), (2, 3, 5), (6, 6, 7)]):
            assert lib.ck_true_bpe_add_merge(h, *pair, rank) == 0
        assert lib.ck_true_bpe_add_special_token(h, b"<s>", 8) == 0

        def encode(raw, cap=32):
            ids = (ctypes.c_int32 * cap)()
            n = lib.ck_true_bpe_encode(h, raw, len(raw), ids, cap)
            return n if n < 0 else list(ids[:n])

        assert encode("Üb<s>bÜ11".encode()) == [4, 8, 2, 3, 6, 6]
        assert encode(b"11", 1) == -1
        for bad in [b"\x00", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82"]:
            assert encode(bad) == -1
    finally:
        lib.ck_true_bpe_free(h)


def test_case_split_unicode_triples_group_from_left():
    from version.v8.scripts.true_bpe_v8 import ByteBPE

    subprocess.run(["make", "build/libckernel_tokenizer.so"], cwd=ROOT, check=True)
    data = {"added_tokens": [{"id": 4, "special": True, "content": "<s>"}], "model": {
        "vocab": {"1": 0, "11": 1, "111": 2, "1111": 3},
        "merges": [["1", "1"], ["11", "1"], ["11", "11"]],
    }}
    assert ByteBPE(data).encode("1111").ids == [0, 0, 0, 0]
    codec = ByteBPE(data, digit_triples=True)
    assert codec.encode("1111").ids == [2, 0]
    assert codec.encode("11111111").ids == [2, 2, 1]
    assert codec.decode([2, 2, 1]) == "11111111"
    assert codec.decode([2, 4, 1]) == "11111"
