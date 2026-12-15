"""Train a stateless residual draft with a frozen FP32 target vocabulary.

The forward MLP is a checked generated circuit. Python schedules the reverse
pass using CKE kernels. The frozen table has no gradient or optimizer slots.
"""

import ctypes as C
import json
from pathlib import Path

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.mtp_head_train_v8 import circuit


def initialize(width, rank, seed):
    rng = np.random.default_rng(seed)
    g = circuit(1, width, rank)
    return {
        key: (rng.standard_normal(shape) / np.sqrt(shape[1])).astype(np.float32)
        if len(shape) == 2
        else np.zeros(shape, np.float32)
        for key, (shape, _) in g.weights.items()
    }


def checked(x, shape, dtype=np.float32):
    if (
        not isinstance(x, np.ndarray)
        or x.shape != tuple(shape)
        or x.dtype != dtype
        or not x.flags.c_contiguous
        or not x.flags.aligned
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"invalid {dtype} tensor, expected {shape}")
    return x


class DraftHead:
    def __init__(self, directory, rows, table, weights, engine):
        self.rows = rows
        vocab, width = table.shape
        if (
            not 2 <= vocab <= 1_000_000
            or vocab * width >= 2**31
            or rows * vocab >= 2**31
        ):
            raise ValueError("invalid vocabulary size")
        self.table = checked(table, table.shape)
        self.rank = len(weights["down.bias"])
        self.graph = circuit(rows, width, self.rank)
        if weights.keys() != self.graph.weights.keys():
            raise ValueError("wrong draft parameters")
        self.weights = {
            k: checked(weights[k], s).copy() for k, (s, _) in self.graph.weights.items()
        }
        directory = Path(directory)
        directory.mkdir(parents=True)
        self.run, self.arena, self.view, self.library = compile_checked_weight_graph(
            directory, self.graph.circuit, self.weights, self.graph.weights
        )
        layout = json.loads((directory / "layout.json").read_text())
        self.bound = {
            slot["name"]: np.ndarray(
                self.weights[slot["name"]].shape,
                np.float32,
                buffer=self.arena,
                offset=slot["abs_offset"],
            )
            for slot in layout["memory"]["weights"]["entries"]
        }
        self.lib = C.CDLL(str(Path(engine).resolve()))
        p = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
        i = C.c_int
        z = C.c_size_t

        def bind(name, args, restype=None):
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = restype
            return fn

        self.matvec = bind("gemm_blocked_serial", [p, p, C.c_void_p, p, i, i, i])
        self.mm = bind("gemm_microkernel", [p] * 3 + [i] * 4)
        self.backward = bind(
            "gemm_backward_f32_train_parallel_dispatch", [p] * 6 + [i] * 4
        )
        self.gelu = bind("ck_gelu_erf_backward_f32", [p, z, z] * 3 + [p, z, z, z], i)
        self.ce = bind(
            "softmax_cross_entropy_loss",
            [
                p,
                np.ctypeslib.ndpointer(
                    dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED")
                ),
                i,
                i,
                p,
                p,
            ],
        )
        self.adam = bind("adamw_update_f32", [p] * 4 + [z] + [C.c_float] * 5 + [i])
        self.step = 0
        self.moments = {}

    def predict(self, hidden, tokens, *, generic=False):
        vocab, width = self.table.shape
        checked(hidden, (self.rows, width))
        checked(tokens, (self.rows,), np.int32)
        if tokens.min() < 0 or tokens.max() >= vocab:
            raise ValueError("invalid anchor")
        self.view("input")[:, :width] = hidden
        self.view("input")[:, width:] = self.table[tokens]
        self.view("skip_row")[:] = hidden
        if self.run(self.arena, len(self.arena)):
            raise RuntimeError("generated MTP forward failed")
        logits = np.empty((self.rows, vocab), np.float32)
        if self.rows == 1 and not generic:
            self.matvec(self.view("result"), self.table, None, logits, 1, vocab, width)
        else:
            self.mm(self.view("result"), self.table, logits, self.rows, vocab, width, 1)
        return checked(logits, logits.shape)

    def gradients(self, hidden, tokens, labels):
        vocab, width = self.table.shape
        checked(labels, (self.rows,), np.int32)
        if labels.min() < 0 or labels.max() >= vocab:
            raise ValueError("invalid next-token label")
        logits = self.predict(hidden, tokens)
        delta = np.empty_like(logits)
        loss = np.empty(1, np.float32)
        self.ce(logits, labels, self.rows, vocab, delta, loss)
        grad = {k: np.zeros_like(v) for k, v in self.weights.items()}
        output = np.empty_like(hidden)
        self.mm(delta, self.table, output, self.rows, width, vocab, 0)

        def linear(key, src, dy):
            x = self.view(src)
            dx = np.zeros_like(x)
            self.backward(
                dy,
                x,
                self.bound[key + ".weight"],
                dx,
                grad[key + ".weight"],
                grad[key + ".bias"],
                self.rows,
                x.shape[1],
                dy.shape[1],
                1,
            )
            return dx

        dy = linear("up", "active", output)
        dx = np.empty_like(dy)
        n, r = dy.size, self.rank
        if self.gelu(
            self.view("down"),
            n,
            r,
            dy,
            n,
            r,
            dx,
            n,
            r,
            np.empty_like(dx),
            n,
            self.rows,
            r,
        ):
            raise RuntimeError("GELU backward failed")
        linear("down", "input", dx)
        if not np.isfinite(loss).all() or not all(
            np.isfinite(v).all() for v in grad.values()
        ):
            raise ValueError("nonfinite MTP loss or gradient")
        return float(loss[0]), grad

    def train_step(self, hidden, tokens, labels, lr):
        if not 0 < lr <= 1:
            raise ValueError("invalid learning rate")
        loss, grad = self.gradients(hidden, tokens, labels)
        self.step += 1
        for k, w in self.weights.items():
            if k not in self.moments:
                self.moments[k] = np.zeros_like(w), np.zeros_like(w)
            self.adam(
                grad[k],
                w,
                *self.moments[k],
                w.size,
                lr,
                0.9,
                0.999,
                1e-8,
                0.0,
                self.step,
            )
            self.bound[k][:] = checked(w, w.shape)
        return loss
