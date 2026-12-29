"""GGML unit-importance packing with CKE checked projections."""

import ctypes as c
from concurrent.futures import ThreadPoolExecutor

import torch

FORMATS = {"iq1_s": (19, 50), "iq2_xxs": (16, 66), "iq3_xxs": (18, 98)}


class Packed:
    def __init__(self, lib, fmt):
        self.ggml = c.CDLL("./ggml.so")
        self.kind, self.block = FORMATS[fmt]
        self.quant = self.ggml.ggml_quantize_chunk
        self.quant.argtypes = [
            c.c_int,
            c.c_void_p,
            c.c_void_p,
            c.c_int64,
            c.c_int64,
            c.c_int64,
            c.c_void_p,
        ]
        self.quant.restype = c.c_size_t
        self.project = getattr(lib, "linear_rows_" + fmt + "_checked_f32")
        self.project.argtypes = [c.c_void_p, c.c_size_t] * 3 + [c.c_size_t] * 3
        self.decode = getattr(self.ggml, "dequantize_row_" + fmt)
        self.decode.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
        self.decode.restype = None
        self.validated = set()
        self.pool = ThreadPoolExecutor(8 if fmt == "iq3_xxs" else 4)

    def __call__(self, x, w):
        n, k = w.shape
        if (
            k % 256
            or x.shape[1] != k
            or x.dtype != torch.float32
            or w.dtype != torch.float32
        ):
            raise ValueError(w.shape)
        x, w = x.contiguous(), w.contiguous()
        importance = torch.ones(k)
        buf = torch.empty(n * (k // 256) * self.block, dtype=torch.uint8)

        def pack(row):
            count = min(64, n - row)
            return self.quant(
                self.kind,
                w.data_ptr(),
                buf.data_ptr(),
                row * k,
                count,
                k,
                importance.data_ptr(),
            )

        size = sum(self.pool.map(pack, range(0, n, 64)))
        if size != buf.numel():
            raise ValueError(size)
        out = torch.empty(len(x), n)
        status = self.project(
            x.data_ptr(),
            x.numel(),
            buf.data_ptr(),
            size,
            out.data_ptr(),
            out.numel(),
            len(x),
            k,
            n,
        )
        if status:
            raise RuntimeError(status)
        if (n, k) not in self.validated:
            decoded = torch.empty_like(w)
            self.decode(buf.data_ptr(), decoded.data_ptr(), w.numel())
            torch.testing.assert_close(
                out, (x.double() @ decoded.double().T).float(), atol=1e-6, rtol=2e-6
            )
            self.validated.add((n, k))
        return out
