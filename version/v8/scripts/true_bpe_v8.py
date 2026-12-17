"""Checked CKE byte BPE for pinned Split(Isolated) + ByteLevel exports."""
import ctypes as c
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

NEMOTRON_TOKENIZER_SHA256 = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
_LIBRARY = Path(__file__).resolve().parents[3] / "build/libckernel_tokenizer.so"
_I = c.c_int32
_IDS = c.POINTER(_I)


class _Config(c.Structure):
    _fields_ = [("bos", c.c_bool), ("eos", c.c_bool), ("fallback", c.c_bool),
                ("prefix", c.c_int), ("pre", c.c_int)]


def _library():
    try:
        lib = c.CDLL(str(_LIBRARY))
        spans = lib.ck_true_bpe_encode_byte_spans
    except (OSError, AttributeError) as error:
        raise RuntimeError("Build the current tokenizer with make build/libckernel_tokenizer.so") from error
    ptr, string, size = c.c_void_p, c.c_char_p, c.c_int
    lib.ck_true_bpe_create.argtypes = []
    lib.ck_true_bpe_create.restype = ptr
    lib.ck_true_bpe_free.argtypes = [ptr]
    lib.ck_true_bpe_free.restype = None
    lib.ck_true_bpe_set_config.argtypes = [ptr, c.POINTER(_Config)]
    lib.ck_true_bpe_set_config.restype = None
    lib.ck_true_bpe_add_token.argtypes = [ptr, string, _I, c.c_float]
    lib.ck_true_bpe_add_merge.argtypes = [ptr, _I, _I, _I, size]
    spans.argtypes = [ptr, string, size, _IDS, size, _IDS, size]
    lib.ck_true_bpe_decode.argtypes = [ptr, _IDS, size, ptr, size]
    return lib


class ByteBPE:
    """Use the publisher's Unicode boundaries before CKE byte mapping and merges."""

    def __init__(self, data):
        import regex

        split, _ = data["pre_tokenizer"]["pretokenizers"]
        self._pieces = regex.compile(split["pattern"]["Regex"])
        self._added = {item["id"]: SimpleNamespace(**item) for item in data["added_tokens"]}
        self._added_pattern = regex.compile(r"\L<added>", added=[x.content for x in self._added.values()])
        self._vocab = data["model"]["vocab"]
        self._sizes = {i: len(name.encode()) for name, i in self._vocab.items()}
        self._lib = lib = _library()
        self._handle = h = lib.ck_true_bpe_create()
        if not h:
            raise MemoryError("creating CKE BPE")
        weakref.finalize(self, lib.ck_true_bpe_free, h)
        lib.ck_true_bpe_set_config(h, c.byref(_Config(False, False, True, 1, 0)))
        for name, i in self._vocab.items():
            if lib.ck_true_bpe_add_token(h, name.encode(), i, 0):
                raise ValueError("cannot register BPE token")
        for rank, (a, b) in enumerate(data["model"]["merges"]):
            if lib.ck_true_bpe_add_merge(h, self._vocab[a], self._vocab[b], self._vocab[a+b], rank):
                raise ValueError("cannot register BPE merge")

    def token_to_id(self, text):
        return self._vocab.get(text)

    def get_added_tokens_decoder(self):
        return self._added

    def _segment(self, text):
        if not text:
            return []
        raw = text.encode()
        ends = []
        offset = previous = 0
        for piece in self._pieces.finditer(text):
            if piece.start() != previous:
                raise ValueError("uncovered tokenizer span")
            previous = piece.end()
            offset += len(piece.group().encode())
            ends.append(offset)
        if offset != len(raw) or offset > (2**31-5)//3:
            raise ValueError("invalid tokenizer span length")
        ids = (_I * offset)()
        n = self._lib.ck_true_bpe_encode_byte_spans(
            self._handle, raw, offset, (_I * len(ends))(*ends), len(ends), ids, offset)
        if n < 0:
            raise ValueError("CKE byte BPE failed")
        return ids[:n]

    def encode(self, text, *, add_special_tokens=False):
        if add_special_tokens or "\0" in text:
            raise ValueError("expected explicit controls and NUL-free text")
        ids, start = [], 0
        for match in self._added_pattern.finditer(text):
            ids.extend(self._segment(text[start:match.start()]))
            ids.append(self._vocab[match.group()])
            start = match.end()
        ids.extend(self._segment(text[start:]))
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        tokens = []
        for item in ids:
            i = int(item)
            if i not in self._sizes:
                raise ValueError("unknown token ID")
            if not (skip_special_tokens and i in self._added and self._added[i].special):
                tokens.append(i)
        size = 1 + sum(self._sizes[i] for i in tokens)
        if size >= 2**31:
            raise ValueError("decoded text too large")
        buf = c.create_string_buffer(size)
        n = self._lib.ck_true_bpe_decode(self._handle, (_I * len(tokens))(*tokens), len(tokens), buf, size)
        if not 0 <= n < size:
            raise ValueError("CKE byte decode failed")
        return buf.raw[:n].decode(errors="replace")


@lru_cache(maxsize=1)
def _load(blob):
    return ByteBPE(json.loads(blob))


def nemotron_tokenizer(path):
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != NEMOTRON_TOKENIZER_SHA256:
        raise ValueError("unverified Nemotron tokenizer")
    return _load(blob)
