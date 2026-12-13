"""Numerical and compiler acceptance for frozen GGML base projections."""
import ctypes as C
from pathlib import Path
import struct
from copy import deepcopy
import unittest

import numpy as np

from tests.test_v8_lora_training import fixture, lower, training_registry, prepare_lora_weights
from tests.v8_training_test_helpers import certify_training
from version.v8.training.packed_projection import attach_packed_lora, FORMATS

ENGINE = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"


def graph(width):
    ir = fixture()
    for tid, shape in (("weight.up", [width, 4]), ("act.up", [4, width]),
                       ("weight.bridge", [4, width])):
        def resize(obj):
            if isinstance(obj, dict):
                if obj.get("tensor") == tid:
                    obj.update(shape=shape, numel=width * 4)
                for value in obj.values():
                    resize(value)
            elif isinstance(obj, list):
                for value in obj:
                    resize(value)
        resize(ir["ops"])
        ir["tensors"][tid].update(shape=shape, numel=width * 4)
    return ir


def attach(quant, packed, width):
    return attach_packed_lora(graph(width), target="bridge", rank=2, alpha=3,
                              name="demo", quant=quant, packed=packed)


class PackedLoRA(unittest.TestCase):
    def test_bad_geometry(self):
        for quant, length, width in (("fp32", 576, 256), ("q4_k", 576, 255),
                                     ("q4_k", 575, 256), ("q8_0", 137, 32)):
            with self.subTest(quant=quant), self.assertRaises(ValueError):
                attach(quant, bytes(length), width)

    def test_generated_q4_k(self):
        self.certify("q4_k")

    def test_generated_q4_k_muon(self):
        self.certify("q4_k", muon=True)

    def test_generated_q8_0(self):
        self.certify("q8_0")

    def test_adapter_only(self):
        self.certify("q4_k", adapter_only=True)

    def certify(self, quant, adapter_only=False, muon=False):
        rng = np.random.default_rng(1534)
        width = FORMATS[quant][1]
        raw = bytearray()
        codes = rng.integers(0, 16, (4, width), dtype=np.uint8)
        weights = (codes.astype("f") - 8) / 128
        for q in codes:
            if quant == "q4_k":
                # All eight scale/min pairs are one. Bias reconstructs zero code 8.
                raw.extend(struct.pack("<ee", 1/128, 8/128) + bytes([1]*8 + [17]*4))
                pairs = q.reshape(4, 64)
                raw.extend((pairs[:, :32] | (pairs[:, 32:] << 4)).tobytes())
            else:
                raw.extend(struct.pack("<e", 1/128) + (q.astype("b") - 8).tobytes())
        ir, spec = attach(quant, bytes(raw), width)
        if adapter_only:
            for op in ir["ops"]:
                for weight in op.get("weights", {}).values():
                    if weight["tensor"] in ("weight.up", "weight.score"):
                        weight["requires_grad"] = False
                        ir["tensors"][weight["tensor"]]["requires_grad"] = False
        ir2 = lower(ir)
        optimizer_factory = None
        if muon:
            from tests.test_v8_muon_training import hybrid
            optimizer_factory = hybrid
            ir2["config"]["muon_parameters"] = ["up"]
        self.assertNotIn("weight.bridge", ir2["tensors"])
        self.assertTrue(any(op["kernel_id"] == "packed_projection_backward"
                            for op in ir2["backward"]))
        values = dict(features=np.eye(4, dtype="f"),
                      up=rng.normal(0, .1, (width, 4)).astype("f"),
                      score=np.eye(4, dtype="f"))
        values, report = prepare_lora_weights(ir, values, seeds={"demo": 27})
        self.assertNotIn("bridge", report["parameters"])
        damaged = deepcopy(ir)
        damaged["config"]["training_integer_constants"]["aux.lora.demo.packed"][1] ^= 1
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            prepare_lora_weights(damaged, values, mode="resume")

        def oracle(p):
            x = p["features"] @ p["up"].T
            base = x @ x.new_tensor(weights).T
            update = x @ p["lora.demo.a"].T @ p["lora.demo.b"].T
            return (base + update * p["lora.demo.scale"]) @ p["score"].T

        certify_training(self, ir2, training_registry(), values,
                         {"lora.demo.a", "lora.demo.b"} | (set() if adapter_only else {"up", "score"}), oracle,
                         optimizer_factory=optimizer_factory,
                         probe_parameter="lora.demo.b" if adapter_only else "up",
                         learning_rate=.03 if adapter_only else (.01 if quant == "q4_k" else .02), checked_runtime=True, fresh_process=True, check_evaluation=True,
                         precision_label=quant + " frozen / FP32 LoRA",
                         extra_sources=("src/kernels/linear_rows_checked.c",
                                        "src/kernels/transformer_rows_checked.c"))


def block(quant, rng):
    """Pack known logical codes independently of the C decoder."""
    scale = struct.pack("<e", 1 / 64)
    if quant == "q8_0":
        q = rng.integers(-127, 128, 32, dtype="b")
        return scale + q.tobytes(), q.astype(float) / 64
    lanes = FORMATS[quant][1]
    bits = int(quant[1])
    q = rng.integers(0, 1 << bits, lanes, dtype=np.uint8)
    if bits == 6:
        groups = q.reshape(2, 4, 32)
        low = (groups[:, :2] & 15) | (groups[:, 2:] << 4)
        high = np.bitwise_or.reduce([(groups[:, j] >> 4) << (2*j) for j in range(4)])
        return (low.tobytes() + high.tobytes() + bytes([1]*16) + scale,
                (q.astype(float)-32) / 64)
    offset = 5 if quant.endswith(("1", "k")) else (1 << (bits-1))
    if lanes == 256:
        header = scale + struct.pack("<e", offset/64) + bytes([1]*8+[17]*4)
        if bits == 5:
            header += np.packbits(q.reshape(8, 32).T >> 4, axis=1, bitorder="little").tobytes()
        qlo = q.reshape(4, 64)
    else:
        header = scale + (struct.pack("<e", -offset/64) if quant.endswith("1") else b"")
        if bits == 5:
            header += np.packbits(q >> 4, bitorder="little").tobytes()
        qlo = q.reshape(1, 32)
    lo, hi = np.split(qlo, 2, axis=1)
    return header + ((lo & 15) | (hi << 4)).tobytes(), (q.astype(float)-offset) / 64


@unittest.skipUnless(ENGINE.exists(), "build the native engine first")
class PackedProjectionKernel(unittest.TestCase):
    def test_forward_and_adjoint(self):
        lib = C.CDLL(str(ENGINE))
        rng = np.random.default_rng(903)
        for quant, (tag, lanes, _) in FORMATS.items():
            with self.subTest(quant=quant):
                blocks, codes = zip(*(block(quant, rng) for _ in range(9)))
                w = np.concatenate(codes).reshape(3, 3*lanes)
                raw = struct.pack("<i", tag) + b"".join(blocks)
                words = np.frombuffer(raw + bytes(-len(raw) % 4), dtype="<i4")
                for suffix, matrix in (("forward", w.T), ("backward", w)):
                    fn = getattr(lib, "ck_packed_projection_" + suffix)
                    fn.argtypes = [C.c_void_p]*3 + [C.c_size_t]*4 + [C.c_int]
                    fn.restype = C.c_int
                    x = rng.standard_normal((5, matrix.shape[0])).astype("f")
                    out = np.full((5, matrix.shape[1]), 123., dtype="f")
                    args = [x.ctypes.data, words.ctypes.data, out.ctypes.data,
                            5, 3*lanes, 3, words.size, tag]
                    for pos, value in ((2, x.ctypes.data), (3, 0), (4, 3*lanes-1),
                                       (5, 2**63), (6, words.size-1), (7, 0)):
                        bad = args.copy()
                        bad[pos] = value
                        self.assertLess(fn(*bad), 0)
                        self.assertTrue((out == 123.).all())
                    for _ in range(2):
                        self.assertEqual(fn(*args), 0)
                        np.testing.assert_allclose(out, x @ matrix, atol=3e-5, rtol=3e-5)
                    self.assertEqual(words.tobytes()[:len(raw)], raw)
