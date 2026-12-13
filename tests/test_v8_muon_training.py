"""Opt-in matrix optimizer, independent tensor arithmetic and native resume."""
import ctypes as C
from pathlib import Path
import unittest

import numpy as np
import pytest

from tests.test_v8_selective_training import fixture, lower
from tests.v8_training_test_helpers import certify_training
from version.v8.scripts import codegen_train_runtime_v8 as emitter
from version.v8.scripts import generate_train_layout_v8 as layout
from version.v8.scripts.lower_circuit_training_v8 import training_registry

ENGINE = Path(__file__).resolve().parents[1] / "build/libckernel_engine.so"


def reference(weight, grad, moment, lr):
    # Independent FP64 oracle using the polynomial from KellerJordan/Muon.
    momentum = .95 * moment.double() + .05 * grad.double()
    x = .95 * momentum + .05 * grad.double()
    rows, cols = x.shape
    if rows > cols:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x - 4.775 * (a @ x) + 2.0315 * (a @ (a @ x))
    if rows > cols:
        x = x.T
    return weight.double() * (1-.01*lr) - lr * max(1, rows/cols)**.5 * x, momentum


def hybrid(parameters, trainable, lr):
    import torch
    up = parameters["up"]
    opt = torch.optim.AdamW([parameters[k] for k in sorted(trainable-{"up"})],
                            lr=lr, weight_decay=.01, foreach=False)
    opt.state[up] = dict(exp_avg=torch.zeros_like(up), exp_avg_sq=torch.zeros_like(up))

    class Mixed:
        state = opt.state

        def zero_grad(self):
            up.grad = None
            opt.zero_grad()

        @torch.no_grad()
        def step(self):
            buf = self.state[up]["exp_avg"]
            w, m = reference(up, up.grad, buf, lr)
            up.copy_(w)
            buf.copy_(m)
            opt.step()
    return Mixed()


def test_unavailable_targets_rejected():
    ir = lower(fixture())
    manifest = dict(config=ir["config"])
    plan = layout.build_layout(ir, manifest, 64, strict=True)
    for targets in (["unknown"], ["bridge"], ["up", "up"], "up"):
        ir["config"]["muon_parameters"] = targets
        with pytest.raises(ValueError, match="Muon|muon_parameters"):
            emitter.generate_c(ir, training_registry(), manifest=manifest, layout=plan)


@unittest.skipUnless(ENGINE.exists(), "build native engine")
class MuonParity(unittest.TestCase):
    def test_shapes_and_rejection(self):
        torch = pytest.importorskip("torch")
        fn = C.CDLL(str(ENGINE)).ck_muon_prepare_f32
        fn.argtypes = [C.c_void_p]*4 + [C.c_size_t]*3 + [C.c_float]*2
        fn.restype = C.c_int
        rng = np.random.default_rng(1543)
        for shape in ((3, 7), (7, 3), (5, 5), (2, 19)):
            g, w, m = rng.normal(size=(3, *shape)).astype("f")
            scratch = np.empty(3*w.size + 2*min(shape)**2, "f")
            args = [g.ctypes.data, w.ctypes.data, m.ctypes.data, scratch.ctypes.data,
                    scratch.size, *shape, .03, .01]
            for i, bad in ((3, w.ctypes.data), (4, scratch.size-1), (5, 0),
                           (6, 2**62), (7, float("nan"))):
                broken = args.copy()
                broken[i] = bad
                self.assertLess(fn(*broken), 0)
            for zero in (False, True):
                if zero:
                    g.fill(0)
                    m.fill(0)
                expected = reference(torch.tensor(w), torch.tensor(g), torch.tensor(m), .03)
                self.assertEqual(fn(*args), 0)
                for actual, ref in zip(scratch[:2*w.size].reshape(2, *shape), expected):
                    np.testing.assert_allclose(actual, ref.numpy(), atol=2e-6, rtol=2e-6)

    def test_generated_hybrid(self):
        ir = lower(fixture())
        ir["config"]["muon_parameters"] = ["up"]
        values = {n: np.eye(4, dtype="f") for n in ("up", "bridge", "score", "features")}

        def forward(p):
            return p["features"] @ p["up"].T @ p["bridge"].T @ p["score"].T

        certify_training(self, ir, training_registry(), values, {"up", "score"}, forward,
                         optimizer_factory=hybrid, fresh_process=True, check_evaluation=True)
