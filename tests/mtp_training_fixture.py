"""Offline bindings for checked inference and generated C training."""

import ctypes as C
import subprocess
import weakref
from pathlib import Path

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.mtp_head_train_v8 import circuit, generate_training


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
        self.lib = C.CDLL(str(Path(engine).resolve()))
        p = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
        i = C.c_int

        def bind(name, args, restype=None):
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = restype
            return fn

        self.matvec = bind("gemm_blocked_serial", [p, p, C.c_void_p, p, i, i, i])
        self.mm = bind("gemm_microkernel", [p] * 3 + [i] * 4)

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


class Trainer:
    """Bind batches and export snapshots. Each update is one generated entry."""

    def __init__(self, folder, rows, table, weights, engine):
        self.rows = rows
        self.table = checked(table, table.shape)
        self.shapes = {k: v.shape for k, v in weights.items()}
        for k, v in weights.items():
            checked(v, self.shapes[k])
        folder.mkdir(parents=True)
        self.report = generate_training(
            folder, rows, table.shape[1], len(weights["down.bias"]), weights, table
        )
        root = Path(__file__).resolve().parents[1]
        engine = Path(engine).resolve()
        so = folder / "train.so"
        subprocess.run(
            [
                "cc",
                "-shared",
                "-O2",
                "-fPIC",
                "-Wl,-z,defs",
                "-I" + str(root / "include"),
                f"-DCK_NUM_TOKENS={rows}",
                "-DCK_ADAMW_WEIGHT_DECAY=0.0f",
                str(folder / "train.c"),
                str(root / "src/kernels/linear_rows_checked.c"),
                str(engine),
                "-Wl,-rpath," + str(engine.parent),
                "-lm",
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = self.lib = C.CDLL(str(so.resolve()))
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
        i = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        lib.ck_train_init.argtypes = [f, i, C.c_int]
        lib.ck_train_set_float_inputs_ex.argtypes = [f, C.c_size_t]
        lib.ck_train_step_ex.argtypes = [i, i, C.c_int, f, C.c_float]
        lib.ck_train_export_parameter_gradient_snapshot.argtypes = [f, C.c_int]
        lib.ck_train_export_weight_snapshot.argtypes = [f, C.c_int]
        lib.ck_train_free.restype = None
        self.close = weakref.finalize(self, lib.ck_train_free)
        params = {**weights, "projection": table}
        sizes = np.array(self.report["init_weight_numel"], np.int32)
        packed = np.concatenate(
            [params[k].ravel() for k in self.report["init_weight_order"]]
        )
        if packed.size != sizes.sum() or lib.ck_train_init(
            packed, sizes, len(sizes)
        ) != len(sizes):
            raise RuntimeError("generated training initialization failed")

    def train_step(self, hidden, tokens, labels, lr):
        vocab, width = self.table.shape
        checked(hidden, (self.rows, width))
        for ids in (tokens, labels):
            checked(ids, (self.rows,), np.int32)
            if ids.min() < 0 or ids.max() >= vocab:
                raise ValueError("invalid token")
        if not 0 < np.float32(lr) <= 1:
            raise ValueError("invalid learning rate")
        batch = np.concatenate(
            [np.hstack([hidden, self.table[tokens]]).ravel(), hidden.ravel()]
        )
        if self.lib.ck_train_set_float_inputs_ex(batch, batch.size) != batch.size:
            raise RuntimeError("training input binding failed")
        loss = np.full(1, np.nan, np.float32)
        status = self.lib.ck_train_step_ex(tokens, labels, self.rows, loss, lr)
        if status <= 0 or not np.isfinite(loss[0]):
            raise RuntimeError(f"generated training failed: {status}")
        return float(loss[0])

    def snapshot(self, gradient=False):
        if gradient:
            names = self.report["parameter_gradient_order"]
            sizes = self.report["parameter_gradient_numel"]
            export = self.lib.ck_train_export_parameter_gradient_snapshot
        else:
            names = self.report["init_weight_order"]
            sizes = self.report["init_weight_numel"]
            export = self.lib.ck_train_export_weight_snapshot
        packed = np.empty(sum(sizes), np.float32)
        if export(packed, packed.size) != packed.size:
            raise RuntimeError("training snapshot failed")
        result = {}
        offset = 0
        for k, size in zip(names, sizes, strict=True):
            data = packed[offset : offset + size]
            if k == "projection":
                if not np.array_equal(data, self.table.ravel()):
                    raise ValueError("frozen projection changed")
            else:
                result[k] = checked(data.reshape(self.shapes[k]), self.shapes[k]).copy()
            offset += size
        return result
