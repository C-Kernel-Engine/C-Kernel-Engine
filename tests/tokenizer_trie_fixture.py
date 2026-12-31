"""Construct an opaque tokenizer with a small UTF-8 vocabulary for ABI tests."""

import ctypes
from pathlib import Path

import numpy as np


def trie_handle(tmp_path, request, sources):
    import subprocess

    # The fixture owns construction and teardown. Only the checked entry encodes.
    library = tmp_path / "fixture.so"
    subprocess.run(
        [
            "gcc",
            "-std=gnu11",
            "-O2",
            "-shared",
            "-fPIC",
            "-Iinclude",
            *sources,
            "-lm",
            "-o",
            str(library),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    lib = ctypes.CDLL(str(library))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.ck_tokenizer_create.argtypes = [integer]
    lib.ck_tokenizer_create.restype = ptr
    lib.ck_tokenizer_free.argtypes = [ptr]
    lib.ck_tokenizer_free.restype = None
    lib.ck_tokenizer_load_binary.argtypes = [ptr, integer, ptr, ctypes.c_char_p, integer, ptr]
    handle = lib.ck_tokenizer_create(0)
    assert handle
    request.addfinalizer(lambda: lib.ck_tokenizer_free(handle))
    offsets = np.array([0, 2, 4, 7], dtype="i4")
    vocab = b"a\0b\0ab\0\xc3\xa9\0"
    assert lib.ck_tokenizer_load_binary(handle, 4, offsets.ctypes.data, vocab, 0, None) == 0
    return handle
