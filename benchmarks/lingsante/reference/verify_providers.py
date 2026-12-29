"""Exercise the native ABI offline with a real layer and compare serial packing."""

import ctypes as c
import os
import sqlite3
import statistics
import time

import torch

from packed import FORMATS, Packed
from fp8_reference import Checkpoint, restore, route


def verify(lib, fmt, x, w):
    projector = Packed(lib, fmt)
    parallel = projector(x, w)
    n, k = w.shape
    buf = torch.empty(n * k // 256 * projector.block, dtype=torch.uint8)
    importance = torch.ones(k)
    size = projector.quant(
        projector.kind, w.data_ptr(), buf.data_ptr(), 0, n, k, importance.data_ptr()
    )
    if size != buf.numel():
        raise ValueError(size)
    output = torch.empty(len(x), n)
    times = []
    for _ in range(23):
        start = time.perf_counter_ns()
        status = projector.project(
            x.data_ptr(),
            x.numel(),
            buf.data_ptr(),
            size,
            output.data_ptr(),
            output.numel(),
            len(x),
            k,
            n,
        )
        times.append(time.perf_counter_ns() - start)
        if status:
            raise RuntimeError(status)
    torch.testing.assert_close(output, parallel, atol=0, rtol=0)
    return statistics.median(times[2:]) / 1e6


if __name__ == "__main__":
    os.environ["LING_OFFLINE"] = "1"
    torch.manual_seed(14)
    torch.set_num_threads(4)
    cp = Checkpoint()
    lib = c.CDLL("./providers.so")
    x = torch.randn(1, 4096)
    gate = torch.randn(512, 4096) / 64
    bias = torch.zeros(512)
    bias[-1] = 10
    ids, _ = route(lib, x, {"mlp.gate": gate, "mlp.gate.expert_bias": bias})
    if ids[0, 0].item() != 511:
        raise ValueError(ids)
    bank = restore(cp.load(cp.prefetch([(4, 106)])), "model.layers.4.mlp.experts.106.")
    with sqlite3.connect("comparison.sqlite3") as db:
        db.execute(
            "create table if not exists warm_projection(format text,threads integer,median_ms real,primary key(format,threads))"
        )
        for fmt in FORMATS:
            elapsed = verify(lib, fmt, x, bank["gate_proj"])
            threads = int(os.environ["CK_NUM_THREADS"])
            db.execute(
                "insert or replace into warm_projection values(?,?,?)",
                (fmt, threads, elapsed),
            )
            print(fmt, threads, elapsed)
