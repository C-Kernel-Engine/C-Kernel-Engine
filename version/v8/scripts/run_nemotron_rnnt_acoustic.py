"""Run generated Nemotron RNNT decoding over supplied acoustic rows."""

import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from version.v8.scripts.build_nemotron_asr_predictor import build_circuit as predictor_graph
from version.v8.scripts.build_nemotron_asr_rnnt_joint import build_circuit as joint_graph
from version.v8.scripts.checked_circuit_authoring_v8 import declared_f32_weight_shapes
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.capture_nemotron_asr_streaming_reference import MODEL_SHA256, digest


ENTRY = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t)
FP = C.POINTER(C.c_float)
IP = C.POINTER(C.c_int32)
SOURCE = Path(__file__).resolve().parents[1] / "src" / "ck_rnnt_greedy_v8.c"


class Bindings(C.Structure):
    _fields_ = [
        ("predictor", ENTRY), ("joint", ENTRY),
        ("predictor_arena", C.c_void_p), ("joint_arena", C.c_void_p),
        ("predictor_bytes", C.c_size_t), ("joint_bytes", C.c_size_t),
        ("token", IP), ("acoustic", FP), ("prediction", FP), ("predicted", FP), ("selected", IP),
        ("state_in", C.POINTER(FP)), ("state_out", C.POINTER(FP)),
        ("acoustic_width", C.c_size_t), ("predictor_width", C.c_size_t),
        ("vocabulary", C.c_size_t), ("state_rows", C.c_size_t),
    ]


class Decoder:
    def __init__(self, folder, predictor, joint, *, blank=1024, max_symbols=10):
        vocabulary, width = predictor["embedding.weight"].shape
        self.encoder_width = joint["encoder_projector.weight"].shape[1]
        self.blank, self.max_symbols = blank, max_symbols
        if not 0 <= blank < vocabulary or type(max_symbols) is not int or max_symbols < 1:
            raise ValueError("invalid RNNT control values")
        pg, pc, pw = predictor_graph(width=width, vocab=vocabulary)
        jg, jc = joint_graph(1, encoder_width=self.encoder_width, joint_width=width, vocab=vocabulary)
        jw = {name: (shape, "F32") for name, shape in declared_f32_weight_shapes(jg).items()}
        for directory in ("predictor", "joint"):
            (folder / directory).mkdir(parents=True, exist_ok=True)
        self.predictor = compile_checked_weight_graph(folder / "predictor", pg, predictor, pw, source_config=pc)
        self.joint = compile_checked_weight_graph(folder / "joint", jg, joint, jw, source_config=jc)
        pfn, pa, pv, _ = self.predictor
        jfn, ja, jv, _ = self.joint
        state_in = (FP * 4)(*(pv(f"{kind}_in_{i}").ctypes.data_as(FP)
                              for kind in ("hidden", "cell") for i in range(2)))
        state_out = (FP * 4)(*(pv(f"{kind}_out_{i}").ctypes.data_as(FP)
                               for kind in ("hidden", "cell") for i in range(2)))
        self.bindings = Bindings(
            C.cast(pfn, ENTRY), C.cast(jfn, ENTRY), C.addressof(pa), C.addressof(ja), len(pa), len(ja),
            pv("token", np.int32).ctypes.data_as(IP), jv("acoustic").ctypes.data_as(FP),
            jv("prediction").ctypes.data_as(FP), pv("prediction").ctypes.data_as(FP),
            jv("selected", np.int32).ctypes.data_as(IP), state_in, state_out, self.encoder_width, width, vocabulary, 4,
        )
        path = folder / "rnnt_greedy.so"
        subprocess.run([os.environ.get("CC", "cc"), "-O2", "-Werror", "-Wall", "-Wextra",
                        "-std=c11", "-shared", "-fPIC", str(SOURCE), "-o", str(path)], check=True)
        self.native = C.CDLL(str(path))
        self.decode_entry = self.native.ck_rnnt_greedy_decode_v8
        self.decode_entry.argtypes = [C.POINTER(Bindings), FP, C.c_size_t, C.c_int32, C.c_size_t,
                                      IP, C.c_size_t, IP, C.c_size_t, C.POINTER(C.c_size_t)]
        self.decode_entry.restype = C.c_int

    def decode(self, frames):
        if frames.dtype != np.float32 or frames.ndim != 2 or frames.shape[1] != self.encoder_width or not len(frames):
            raise ValueError(f"expected a nonempty FP32 [frames, {self.encoder_width}] array")
        acoustic = np.ascontiguousarray(frames)
        capacity = 1 + len(frames) * self.max_symbols
        output, scratch = np.empty(capacity, dtype=np.int32), np.empty(capacity, dtype=np.int32)
        written = C.c_size_t()
        result = self.decode_entry(C.byref(self.bindings), acoustic.ctypes.data_as(FP), len(frames),
            self.blank, self.max_symbols, output.ctypes.data_as(IP), capacity,
            scratch.ctypes.data_as(IP), capacity, C.byref(written))
        if result:
            raise RuntimeError(f"native RNNT decode rejected input ({result})")
        return output[:written.value].copy()


def load_weights(checkpoint):
    from safetensors import safe_open

    asset = checkpoint / "model.safetensors"
    if digest(asset) != MODEL_SHA256:
        raise ValueError("expected the pinned Nemotron RNNT checkpoint")
    predictor, joint = {}, {}
    with safe_open(asset, framework="numpy") as archive:
        for name in archive.keys():
            if name.startswith("decoder."):
                predictor[name.removeprefix("decoder.")] = archive.get_tensor(name)
            elif name.startswith(("joint.", "encoder_projector.")):
                joint[name] = archive.get_tensor(name)
    return predictor, joint


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "build-dir", "acoustic"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    decoder = Decoder(args.build_dir, *load_weights(args.checkpoint))
    events = decoder.decode(np.load(args.acoustic, allow_pickle=False))
    tokens = events[events != decoder.blank].tolist()
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    print(json.dumps({"events": events.tolist(), "tokens": tokens, "text": tokenizer.decode(tokens)}))


if __name__ == "__main__":
    main()
