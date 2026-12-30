"""Single-core U8 x I8 panel comparison with a separate int64 oracle."""
import argparse
import ctypes as ct
import json
from itertools import cycle
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from version.v8.scripts.checked_bundle_evidence_v8 import checked_target_flags
from version.v8.scripts.performance_ledger_v8 import digest


def build(folder, target):
    so = folder / (target+".so")
    subprocess.run(["cc", "-std=c11", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
                    *checked_target_flags(target), "-Iinclude", "src/kernels/affine_pointwise_checked.c",
                    "src/ck_threadpool.c", "src/ckernel_strict.c", "-lm", "-ldl", "-lpthread",
                    "-o", str(so)], cwd=ROOT, check=True)
    lib = ct.CDLL(str(so))
    fn = lib.affine_pointwise_u8_i8_u8
    fn.argtypes = [ct.c_void_p, ct.c_size_t]*5 + [ct.c_size_t]*5
    return fn, digest(so.read_bytes())


def panel(providers, p, k, o, repeats=11):
    rng = np.random.default_rng(42)
    x = rng.integers(0, 256, (p, k), dtype=np.uint8)
    w = rng.integers(-128, 128, (o, k), dtype=np.int8)
    x[0] = 255
    w[0, :4] = [-128, -128, 127, 127]
    blocks = (o+15)//16
    packed = np.ascontiguousarray(np.pad(w, ((0, blocks*16-o), (0, 0))).reshape(
        blocks, 16, k//4, 4).transpose(0, 2, 1, 3))
    scales = np.full(blocks*16, 1/4096, dtype=np.float32)
    bias = np.zeros(blocks*16, dtype=np.int32)
    bias[:o] = -128*w.sum(axis=1)
    expected = np.clip(np.rint(((x.astype(np.int64)-128) @ w.T).astype(np.float32)*scales[:o])
                       + 128, 0, 255).astype(np.uint8)
    output = np.empty_like(expected)
    args = [v for a in (x, packed, bias, scales, output) for v in (a.ctypes.data, a.size)]
    args.extend((k, o, p, blocks, 128))
    timings = {isa: [] for isa in providers}
    # Reverse on warmup, then alternate provider order on measured trials.
    order = tuple(providers)
    orders = cycle((order[::-1], order))
    for trial in range(repeats+1):
        for isa in next(orders):
            fn, _ = providers[isa]
            output[:] = expected ^ 255
            start = perf_counter_ns()
            status = fn(*args)
            elapsed = perf_counter_ns()-start
            if status:
                raise RuntimeError("checked pointwise rejected input")
            np.testing.assert_array_equal(output, expected)
            if trial:
                timings[isa].append(elapsed)
    return dict(shape=[p, k, o], expected_sha256=digest(expected.tobytes()), ns=timings,
                median_ms={isa: median(times)/1e6 for isa, times in timings.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1 or os.environ.get("CK_NUM_THREADS") != "1":
        parser.error("pin one CPU and set CK_NUM_THREADS=1")
    with tempfile.TemporaryDirectory() as tmp:
        providers = {isa: build(Path(tmp), isa) for isa in ("portable", args.target)}
        result = dict(cpu=sorted(os.sched_getaffinity(0)), libraries={k: v[1] for k, v in providers.items()},
                      panels=[panel(providers, 197, 192, n) for n in (192, 768)])
    args.out.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
