"""Native uncased WordPiece boundary tests and optional publisher comparison."""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
import random
import subprocess

import pytest

from version.v8.scripts.wordpiece_unicode_v8 import write_unicode_header

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ["[UNK]", "play", "##ing", "##er", "[CLS]", "[PAD]", "[MASK]", "[SEP]",
         "cafe", "!", "中", "a", "##a", "b", "##b", "##é", "##σ", "ο"]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    build = tmp_path_factory.mktemp("wordpiece")
    write_unicode_header(build / "wordpiece_unicode.h")
    sources = ("wordpiece", "hash_table", "murmurhash3", "utf8")
    output = build / "wordpiece.so"
    subprocess.run([os.getenv("CC", "cc"), "-std=c11", "-D_POSIX_C_SOURCE=200809L",
                    "-shared", "-fPIC", "-O2", "-I", ROOT / "include", "-I", build,
                    *(ROOT / "src/tokenizer" / (s + ".c") for s in sources),
                    "-o", output], check=True)
    dll = ct.CDLL(str(output))
    dll.ck_wordpiece_load.argtypes = [ct.c_char_p]
    dll.ck_wordpiece_load.restype = ct.c_void_p
    dll.ck_wordpiece_encode.argtypes = [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int32), ct.c_int]
    dll.ck_wordpiece_encode.restype = ct.c_int
    dll.ck_wordpiece_free.argtypes = [ct.c_void_p]
    dll.ck_wordpiece_free.restype = None
    return dll


@contextmanager
def tokenizer(lib, tmp_path, vocab):
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab), encoding="utf-8")
    handle = lib.ck_wordpiece_load(bytes(path))
    assert handle

    def encode(text, capacity=256):
        ids = (ct.c_int32 * (capacity + 1))()
        ids[capacity] = -99
        n = lib.ck_wordpiece_encode(handle, text if isinstance(text, bytes) else text.encode(),
                                    ids, capacity)
        assert n <= capacity and ids[capacity] == -99
        return ids[:n] if n >= 0 else None
    try:
        yield encode
    finally:
        lib.ck_wordpiece_free(handle)


def test_uncased_wordpiece(lib, tmp_path):
    with tokenizer(lib, tmp_path, VOCAB) as encode:
        assert encode("", 2) == [4, 7]
        assert encode("PLAYER playing! CAFÉ中Cafe\u0301") == [4, 1, 3, 1, 2, 9, 8, 10, 8, 7]
        assert encode("a\u200bb\xa0ΟΣ") == [4, 11, 14, 17, 16, 7]
        assert encode("a[MASK]b[CLS][PAD][UNK][SEP]") == [4, 11, 6, 13, 4, 5, 0, 7, 7]
        assert encode("playingz", 3) == [4, 0, 7]  # Don't keep valid prefixes.
        assert encode("a" * 100) == [4, 11] + [12] * 99 + [7]
        assert encode("a" * 101) == [4, 0, 7]
        assert encode("playing", 4) == [4, 1, 2, 7]
        for text, capacity in (("", 1), ("playing", 3), ("[MASK]", 2), ("a!", 3)):
            assert encode(text, capacity) is None
        for invalid in (b"\xc0\xaf", b"\xf5\x80\x80\x80", b"\xed\xa0\x80", b"\xe2", b"\x80"):
            assert encode(invalid) is None


def test_invalid_vocabulary(lib, tmp_path):
    path = tmp_path / "invalid.txt"
    valid = "\n".join(VOCAB).encode()
    for payload in (b"word", valid + b"\nplay", valid + b"\n\n", valid + b"\nx\x00y",
                    valid + b"\n\xff"):
        path.write_bytes(payload)
        assert not lib.ck_wordpiece_load(bytes(path))


def test_publisher_wordpiece(lib, tmp_path):
    checkpoint = os.getenv("CK_BERT_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_BERT_CHECKPOINT for a publisher WordPiece comparison")
    reference = pytest.importorskip("tokenizers").Tokenizer.from_file(
        str(Path(checkpoint) / "tokenizer.json"))
    reference.no_truncation()
    reference.no_padding()
    vocab = reference.get_vocab(with_added_tokens=False)
    samples = [
        "", "Backup file permissions before restoring a database.",
        "Write a C function to validate an IPv6 address and return errno.",
        "tmp/v1.2.3_β\tC++\r\nupgrading", "Café CAFe\u0301 İstanbul Straße",
        "Greek ΟΣ and 한국어, 中文 and हिन्दी", "a\u200db\u0085c\u202fd\ufffd",
        "Hello[SEP]World [MASK] [PAD] [CLS] [UNK] [mask]", "😅💡🚀",
        "a" * 100, "b" * 101, "word " * 200, "a\U0001e4ecb a\U00011a42b",
    ]
    # Cover every vocabulary spelling and probe rare punctuation and marks
    # across Unicode versions without requiring a checkpoint download.
    rng = random.Random(53130)
    samples.extend(vocab)
    samples.extend("A" + chr(cp) + "ß" for cp in (rng.randrange(1, 0x110000)
                   for _ in range(20000)) if not 0xD800 <= cp <= 0xDFFF)
    with tokenizer(lib, tmp_path, sorted(vocab, key=vocab.get)) as encode:
        for text in samples:
            expected = reference.encode(text).ids
            assert encode(text, len(expected)) == expected
            assert encode(text, len(expected) - 1) is None
