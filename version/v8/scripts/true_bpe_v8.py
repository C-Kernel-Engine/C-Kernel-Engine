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
        lib.ck_true_bpe_case_split_policy.argtypes = []
        encode = lib.ck_true_bpe_encode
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
    encode.argtypes = [ptr, string, size, _IDS, size]
    lib.ck_true_bpe_encode_byte_spans.argtypes = [ptr, string, size, _IDS, size, _IDS, size]
    lib.ck_true_bpe_add_special_token.argtypes = [ptr, string, _I]
    lib.ck_true_bpe_decode.argtypes = [ptr, _IDS, size, ptr, size]
    return lib


class ByteBPE:
    """Use the publisher's Unicode boundaries before CKE byte mapping and merges."""

    def __init__(self, data, *, digit_triples=False, cjk_triples=False, gpt2=False):
        self._added = {item["id"]: SimpleNamespace(**item) for item in data["added_tokens"]}
        self._vocab = dict(data["model"]["vocab"])
        if cjk_triples:
            self._vocab.update({item.content: i for i, item in self._added.items()})
        self._sizes = {i: len(name.encode()) for name, i in self._vocab.items()}
        self._lib = lib = _library()
        self._handle = h = lib.ck_true_bpe_create()
        if not h:
            raise MemoryError("creating CKE BPE")
        weakref.finalize(self, lib.ck_true_bpe_free, h)
        policy = lib.ck_true_bpe_case_split_policy()
        if gpt2:
            if digit_triples or cjk_triples:
                raise ValueError("incompatible pretokenizer policies")
            policy = 0  # CK_BPE_PRETOKENIZER_GPT2, single digits and mixed-case words
        elif cjk_triples:
            lib.ck_true_bpe_cjk_triples_policy.argtypes = []
            policy = lib.ck_true_bpe_cjk_triples_policy()
        elif digit_triples:
            lib.ck_true_bpe_case_split_triples_policy.argtypes = []
            policy = lib.ck_true_bpe_case_split_triples_policy()
        lib.ck_true_bpe_set_config(h, c.byref(_Config(False, False, True, 1, policy)))
        for name, i in self._vocab.items():
            if lib.ck_true_bpe_add_token(h, name.encode(), i, 0):
                raise ValueError("cannot register BPE token")
        for i, item in self._added.items():
            if lib.ck_true_bpe_add_special_token(h, item.content.encode(), i):
                raise ValueError("cannot register added token")
        for rank, (a, b) in enumerate(data["model"]["merges"]):
            if lib.ck_true_bpe_add_merge(h, self._vocab[a], self._vocab[b], self._vocab[a+b], rank):
                raise ValueError("cannot register BPE merge")

    def token_to_id(self, text):
        return self._vocab.get(text)

    def get_added_tokens_decoder(self):
        return self._added

    def encode(self, text, *, add_special_tokens=False):
        if add_special_tokens or "\0" in text:
            raise ValueError("expected explicit controls and NUL-free text")
        raw = text.encode()
        if len(raw) > (2**31-5)//3:
            raise ValueError("text too large")
        ids = (_I * max(1, len(raw)))()
        n = self._lib.ck_true_bpe_encode(self._handle, raw, len(raw), ids, len(ids))
        if n < 0:
            raise ValueError("CKE byte BPE failed")
        return SimpleNamespace(ids=ids[:n])

    def decode(self, ids, skip_special_tokens=True):
        tokens = []
        for item in ids:
            i = int(item)
            # Publisher controls may be outside the byte vocabulary.
            if skip_special_tokens and i in self._added and self._added[i].special:
                continue
            if i not in self._sizes:
                raise ValueError("unknown token ID")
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


def intellect4_tokenizer(path):
    """Pinned PrimeIntellect/INTELLECT-4 tokenizer.json, revision 77108025."""
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != "d530214eb867f380ca0f76c1f2064439b4b1bd6e5056cbff1100fb4088b695ac":
        raise ValueError("unverified INTELLECT-4 tokenizer")
    return ByteBPE(json.loads(blob), cjk_triples=True)
