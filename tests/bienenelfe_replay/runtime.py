"""Checked local safetensors binding and generated C runner. No remote code."""

import ctypes as C
import hashlib
import os
import tempfile
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from safetensors import safe_open
from .memory import Guarded, SavedLayers
from version.v8.bienenelfe.compiler import Config, generate, parameters


class Weight(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("scale", C.c_void_p),
        ("elements", C.c_size_t),
        ("blocks", C.c_size_t),
    ]


Sink = C.CFUNCTYPE(C.c_int, C.c_int, C.c_int, C.POINTER(C.c_double), C.c_size_t)


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root).resolve()
        doc = json.loads((self.root / "config.json").read_text())
        self.granite = doc.get("model_type") == "granitemoehybrid"
        if self.granite:
            from version.v8.bienenelfe.granite import Granite, layout

            self.config = c = Granite(doc)
            self.params = list(layout(c))
        else:
            self.config = c = Config.read(doc)
            self.params = list(parameters(c))
        index = json.loads((self.root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.index = index
        self.files = {}
        offsets = {}
        for name in sorted(set(index.values())):
            path = (self.root / name).resolve()
            if path.parent != self.root or path.suffix != ".safetensors":
                raise ValueError("nonlocal shard")
            # Let the safetensors parser validate all dtype/shape spans before binding.
            with safe_open(path, framework="np") as f:
                if set(f.keys()) != {k for k, v in index.items() if v == name}:
                    raise ValueError("inconsistent shard index")
            data = self.files[name] = np.memmap(path, dtype=np.uint8, mode="r")
            start = 8 + int.from_bytes(data[:8], "little")
            header = json.loads(data[8:start].tobytes())
            for k in index.keys() & header.keys():
                meta = header[k]
                lo, hi = meta["data_offsets"]
                offsets[k] = (
                    data.ctypes.data + start + lo,
                    meta["dtype"],
                    tuple(meta["shape"]),
                    hi - lo,
                )

        def take(key, shape, dtype):
            ptr, kind, extent, nbytes = offsets.pop(key)
            width = {"F8_E4M3": 1, "F32": 4, "BF16": 2}[dtype]
            if (
                kind != dtype
                or extent != shape
                or nbytes != math.prod(shape) * width
                or ptr % width
            ):
                raise ValueError(
                    f"invalid {key}: {kind} {extent}, expected {dtype} {shape}"
                )
            return ptr

        self.weights = (Weight * len(self.params))()
        for i, (key, shape, kind) in enumerate(self.params):
            data = take(key, shape, kind)
            scale, blocks = None, 0
            if kind == "F8_E4M3":
                grid = tuple(dim // c.block for dim in shape)
                scale, blocks = take(key + "_scale_inv", grid, "F32"), math.prod(grid)
                values = np.ctypeslib.as_array((C.c_float * blocks).from_address(scale))
                if not (np.isfinite(values) & (values > 0)).all():
                    raise ValueError(f"invalid scale {key}")
            self.weights[i] = Weight(data, scale, math.prod(shape), blocks)
        if offsets:
            raise ValueError(f"unbound tensor {next(iter(offsets))}")


def compile_c(c, rows, out, context=0):
    out = Path(out).resolve()
    out.mkdir(exist_ok=True, parents=True)
    from version.v8.bienenelfe.granite import Granite, emit

    if isinstance(c, Granite):
        if rows != 1 or not context:
            raise ValueError("Granite supports cached inference only")
        source = emit(c, context)
    else:
        source = generate(c, rows, context)
        source += """
_Static_assert(offsetof(Tape, layers) == 0, "expected saved layers first");
size_t replay_layer_bytes(void) { return sizeof(Layer); }
"""
    tag = hashlib.sha256(source.encode()).hexdigest()[:16]
    folder = Path(tempfile.mkdtemp(prefix=f"decoder_{tag}_", dir=out))
    src = folder / "decoder.c"
    src.write_text(source)
    so = folder / "decoder.so"
    flags = []
    if os.environ.get("CK_REPLAY_THREADPOOL") == "1":
        repo = Path(__file__).resolve().parents[2]
        flags = [
            "-DCK_REPLAY_THREADPOOL",
            "-I",
            str(repo / "include"),
            str(repo / "build/libckernel_engine.so"),
            f"-Wl,-rpath,{repo/'build'}",
            "-pthread",
        ]
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O3",
            "-march=native",
            "-ffp-contract=off",
            "-Wall",
            "-Werror",
            "-fPIC",
            "-shared",
            str(src),
            *flags,
            "-lm",
            "-o",
            str(so),
        ],
        check=True,
    )
    lib = C.CDLL(str(so))
    if isinstance(c, Granite):
        return lib
    lib.ck_tape_bytes.argtypes = [C.c_int]
    lib.ck_tape_bytes.restype = C.c_size_t
    lib.ck_run.argtypes = [
        C.POINTER(Weight),
        C.c_size_t,
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.POINTER(C.c_double),
        Sink,
    ]
    return lib


def run(model, ids, out, targets=None, observer=None, *, memory=None):
    c = model.config
    if (
        not ids
        or any(type(i) is not int or not 0 <= i < c.vocab for i in ids)
        or (
            targets is not None
            and (
                len(ids) != len(targets)
                or observer is None
                or any(type(i) is not int or not 0 <= i < c.vocab for i in targets)
            )
        )
    ):
        raise ValueError("invalid IDs or missing gradient sink")
    lib = compile_c(c, len(ids), out)
    tokens = np.array(ids, dtype=np.int32)
    labels = np.array(targets, dtype=np.int32) if targets is not None else None
    size = lib.ck_tape_bytes(targets is not None)
    if size > 8 * 1024**3:
        raise ValueError("reference tape exceeds 8 GiB")
    arena = Guarded(size)
    tape = arena.data
    output = Guarded(len(ids) * c.vocab * 8)
    logits = output.data.view(np.float64).reshape(len(ids), c.vocab)
    lib.replay_layer_bytes.restype = C.c_size_t
    saved = (
        SavedLayers(tape, len(c.layers), lib.replay_layer_bytes())
        if targets is not None
        else None
    )
    loss = C.c_double()
    errors = []

    @Sink
    def event(layer, slot, ptr, count):
        try:
            if saved is not None:
                saved.event(layer, slot)
            observer(
                layer,
                slot,
                np.ctypeslib.as_array(ptr, shape=(count,)) if count else None,
            )
            return 0
        except BaseException as exc:
            errors.append(exc)
            return -10

    def invoke(nbytes):
        return lib.ck_run(
            model.weights,
            len(model.weights),
            tokens.ctypes.data,
            labels.ctypes.data if targets is not None else None,
            len(ids),
            tape.ctypes.data,
            nbytes,
            logits.ctypes.data,
            logits.size,
            C.byref(loss),
            event if observer is not None else Sink(),
        )

    if invoke(size - 1) != -1:
        raise ValueError("invalid tape capacity accepted")
    rc = invoke(size)
    arena.check()
    output.check()
    if errors:
        raise errors[0]
    if rc:
        raise RuntimeError(f"generated decoder failed at status {rc}")
    if saved is not None:
        result = saved.finish()
        if memory is not None:
            memory.update(
                result,
                tape_bytes=size,
                logit_bytes=logits.nbytes,
                short_tape_rejected=True,
                guards_intact=True,
            )
    return logits, loss.value if targets is not None else None


class Decoder:
    def __init__(self, model, out, context):
        self.model = model
        if context < 1:
            raise ValueError("empty context")
        lib = self.lib = compile_c(model.config, 1, out, context)
        lib.ck_decode.argtypes = [
            C.POINTER(Weight),
            C.c_size_t,
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_size_t,
            C.c_void_p,
            C.c_size_t,
        ]
        lib.ck_cache_bytes.restype = C.c_size_t
        size = lib.ck_cache_bytes()
        if size > 8 * 1024**3:
            raise ValueError("cache too large")
        self.arena = Guarded(size)
        self.cache = self.arena.data
        self.cache.fill(0)
        self.pos = 0

    def step(self, token, readout=True):
        if type(token) is not int or not 0 <= token < self.model.config.vocab:
            raise ValueError("invalid token")
        output = Guarded(self.model.config.vocab * 8) if readout else None
        y = output.data.view(np.float64) if output is not None else None
        if self.pos == 0:
            rc = self.lib.ck_decode(
                self.model.weights,
                len(self.model.weights),
                token,
                0,
                self.cache.ctypes.data,
                self.cache.size - 1,
                None,
                0,
            )
            if rc != (1 if self.model.granite else -1):
                raise ValueError("invalid cache capacity accepted")
        rc = self.lib.ck_decode(
            self.model.weights,
            len(self.model.weights),
            token,
            self.pos,
            self.cache.ctypes.data,
            self.cache.size,
            y.ctypes.data if readout else None,
            y.size if readout else 0,
        )
        self.arena.check()
        if output is not None:
            output.check()
        if rc:
            raise RuntimeError(f"decode failed at position {self.pos}, status {rc}")
        self.pos += 1
        return y
