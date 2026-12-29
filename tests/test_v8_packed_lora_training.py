"""Numerical and compiler acceptance for frozen GGML base projections."""
import ctypes as C
import json
from pathlib import Path
import struct
from copy import deepcopy
import unittest

import numpy as np

from tests.test_v8_lora_training import fixture, lower, training_registry, prepare_lora_weights
from tests.v8_training_test_helpers import certify_training
from version.v8.scripts.codegen_checked_calls_v8 import emit_checked_calls
from version.v8.scripts.compile_checked_bundle_v8 import (
    ROOT, IDENTITY_SYMBOL, _compile_checked_plan, compile_checked_provider_replay,
)
from version.v8.training.packed_projection import attach_packed_lora, FORMATS

MAPS = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps"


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


def attach(quant, packed, width, **kwargs):
    return attach_packed_lora(graph(width), target="bridge", rank=2, alpha=3,
                              name="demo", quant=quant, packed=packed, **kwargs)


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

    def test_generated_q5_k(self):
        self.certify("q5_k")

    def test_generated_q6_k(self):
        self.certify("q6_k")

    def test_generated_small_blocks(self):
        for quant in ("q4_0", "q4_1", "q5_0", "q5_1"):
            with self.subTest(quant=quant):
                self.certify(quant)

    def test_generated_mxfp4(self):
        self.certify("mxfp4")

    def test_generated_nvfp4(self):
        self.certify("nvfp4")

    def test_explicit_tensor_scale(self):
        for scale in (None, 0, -1, float("nan"), float("inf"), 1e-50, True):
            with self.assertRaises(ValueError):
                attach("nvfp4", bytes(4 * 36), 64, tensor_scale=scale)
        with self.assertRaises(ValueError):
            attach("mxfp4", bytes(4 * 17), 32, tensor_scale=1.)

    def test_adapter_only(self):
        self.certify("q4_k", adapter_only=True)

    def certify(self, quant, adapter_only=False, muon=False):
        rng = np.random.default_rng(1534)
        width = FORMATS[quant][1]
        if quant not in ("q4_k", "q8_0"):
            # Scale the wider code ranges to keep the training probe away from saturation.
            divisor = 1024 if quant == "q6_k" else 256
            packed, logical = zip(*(block(quant, rng, divisor) for _ in range(4)))
            raw = b"".join(packed)
            weights = np.stack(logical).astype("f")
        else:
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
        options = {}
        if quant == "nvfp4":
            options["tensor_scale"] = .375
            weights *= .375
        ir, spec = attach(quant, bytes(raw), width, **options)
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

        rate = {"q4_k": .01, "q5_k": .005, "q6_k": .01, "mxfp4": .01, "nvfp4": .01, "q8_0": .02}.get(quant, .015)
        certify_training(self, ir2, training_registry(), values,
                         {"lora.demo.a", "lora.demo.b"} | (set() if adapter_only else {"up", "score"}), oracle,
                         optimizer_factory=optimizer_factory,
                         probe_parameter="lora.demo.b" if adapter_only else "up",
                         learning_rate=.03 if adapter_only else rate, checked_runtime=True,
                         fresh_process=True, check_evaluation=True,
                         precision_label=quant + " frozen / FP32 LoRA",
                         extra_sources=("src/kernels/linear_rows_checked.c",
                                        "src/kernels/transformer_rows_checked.c"))


def block(quant, rng, divisor=64):
    """Pack known logical codes independently of the C decoder."""
    if quant in ("mxfp4", "nvfp4"):
        # Explicit real scale values independent of the native bit decoder.
        if quant == "nvfp4":
            header, scales = bytes([1, 16, 21, 24]), [1/512, 1/32, 13/256, 1/16]
        else:
            exponent = int(rng.integers(-6, -3))
            header, scales = bytes([127 + exponent]), [2. ** exponent]
        codes = rng.integers(0, 16, (len(scales), FORMATS[quant][1] // len(scales)), dtype="u1")
        lo, hi = np.split(codes, 2, axis=1)
        magnitude = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])[codes % 8]
        logical = np.where(codes < 8, magnitude, -magnitude) * np.array(scales)[:, None]
        return header + (lo | (hi << 4)).tobytes(), logical.ravel()
    scale = struct.pack("<e", 1 / divisor)
    if quant == "q8_0":
        q = rng.integers(-127, 128, 32, dtype="b")
        return scale + q.tobytes(), q.astype(float) / divisor
    lanes = FORMATS[quant][1]
    bits = int(quant[1])
    q = rng.integers(0, 1 << bits, lanes, dtype=np.uint8)
    if bits == 6:
        groups = q.reshape(2, 4, 32)
        low = (groups[:, :2] & 15) | (groups[:, 2:] << 4)
        high = np.bitwise_or.reduce([(groups[:, j] >> 4) << (2*j) for j in range(4)])
        return (low.tobytes() + high.tobytes() + bytes([1]*16) + scale,
                (q.astype(float)-32) / divisor)
    offset = 5 if quant.endswith(("1", "k")) else (1 << (bits-1))
    if lanes == 256:
        header = scale + struct.pack("<e", offset/divisor) + bytes([1]*8+[17]*4)
        if bits == 5:
            header += np.packbits(q.reshape(8, 32).T >> 4, axis=1, bitorder="little").tobytes()
        qlo = q.reshape(4, 64)
    else:
        header = scale + (struct.pack("<e", -offset/divisor) if quant.endswith("1") else b"")
        if bits == 5:
            header += np.packbits(q >> 4, bitorder="little").tobytes()
        qlo = q.reshape(1, 32)
    lo, hi = np.split(qlo, 2, axis=1)
    return header + ((lo & 15) | (hi << 4)).tobytes(), (q.astype(float)-offset) / divisor


def test_generated_packed_projection_adjoint(tmp_path):
    runners = {}
    types = ("const float *", "const int32_t *", "float *", "size_t",
             "size_t", "size_t", "size_t", "int")
    for direction, mode in (("forward", "prefill"), ("backward", "backward")):
        provider = f"packed_projection_{direction}"
        path = tmp_path / direction
        path.mkdir()
        kernel = json.loads((MAPS / f"{provider}.json").read_text())
        abi = kernel["call_abi"]["params"]
        entry = {
            "function": f"ck_replay_{provider}",
            "params": [{"name": arg["name"], "c_type": c_type}
                       for arg, c_type in zip(abi, types, strict=True)],
        }
        call = {
            "template_op_id": direction,
            "function": kernel["impl"]["function"],
            "call_abi": {"kernel_id": provider, "source_file": f"{provider}.json"},
            "args": [{"name": arg["name"], "source": arg["source"], "expr": arg["name"]}
                     for arg in abi],
            "returns_status": True,
        }
        if mode == "prefill":
            _, _, _, _, run = compile_checked_provider_replay(path, entry, [call])
        else:
            # The public provider replay helper defaults to prefill. Use the
            # same checked emitter and verifier for the adjoint in backward mode.
            circuit = {"name": entry["function"], "native_entry": entry}
            plan = {
                "entry": entry, "mode": mode, "operations": [call],
                "runtime_extent_contract": {"version": 1, "runtime_lengths": {}},
            }
            (path / "call.json").write_text(json.dumps(plan))
            (path / "layout.json").write_text("{}")
            generated = path / "generated.c"
            generated.write_text(emit_checked_calls(plan, ROOT, provider_replay=True))
            policy = {"openmp": False, "fp_contract": "off", "provider_warnings": "error",
                      "c_standard": "gnu11", "target_isa": "portable", "provider_replay": True}
            _, _, _, _, run = _compile_checked_plan(
                path, {"template": circuit}, circuit, {}, plan, {provider: kernel},
                {entry["function"], IDENTITY_SYMBOL}, set(), generated, policy)

        runners[direction] = run

    rng = np.random.default_rng(903)
    for quant, (tag, lanes, _) in FORMATS.items():
        blocks, codes = zip(*(block(quant, rng) for _ in range(9)))
        weights = np.concatenate(codes).reshape(3, 3 * lanes)
        raw = struct.pack("<i", tag)
        if quant == "nvfp4":
            raw += struct.pack("<f", .375)
            weights *= .375
        raw += b"".join(blocks)
        words = np.frombuffer(raw + bytes(-len(raw) % 4), dtype="<i4")
        for direction, matrix in (("forward", weights.T), ("backward", weights)):
            run = runners[direction]
            x = rng.standard_normal((5, matrix.shape[0])).astype("f")
            out = np.full((5, matrix.shape[1]), 123., dtype="f")
            x_ptr = x.ctypes.data_as(C.POINTER(C.c_float))
            out_ptr = out.ctypes.data_as(C.POINTER(C.c_float))
            packed_ptr = words.ctypes.data_as(C.POINTER(C.c_int32))
            args = [x_ptr, packed_ptr, out_ptr, 5, 3 * lanes, 3, words.size, tag]
            for pos, value in ((2, x_ptr), (3, 0), (4, 3 * lanes - 1),
                               (5, 2**63), (6, words.size - 1), (7, 0)):
                bad = args.copy()
                bad[pos] = value
                assert run(*bad) < 0, (quant, direction, pos)
                np.testing.assert_array_equal(out, 123.)
            if quant in ("mxfp4", "nvfp4"):
                bad = args.copy()
                corrupt = words.copy()
                corrupt.view("u1")[8 if quant == "nvfp4" else 4] = 255
                bad[1] = corrupt.ctypes.data_as(C.POINTER(C.c_int32))
                assert run(*bad) < 0
                if quant == "nvfp4":
                    corrupt[:] = words
                    corrupt[1] = 0
                    assert run(*bad) < 0
            for _ in range(2):
                assert run(*args) == 0, (quant, direction)
                np.testing.assert_allclose(out, x @ matrix, atol=3e-5, rtol=3e-5)
            assert words.tobytes()[:len(raw)] == raw
