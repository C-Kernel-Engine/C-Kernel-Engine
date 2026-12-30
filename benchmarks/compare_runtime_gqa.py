"""Replay one FP16-cache causal attention shape against both pinned GGML CPU builds."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

if __package__:
    from . import runtime_ledger as ledger
    from .bench_qwen38_long_attention import load_functions, ptr
else:
    import runtime_ledger as ledger
    from bench_qwen38_long_attention import load_functions, ptr


def compare(expected, actual):
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("invalid output shape or nonfinite output")
    error = np.abs(expected - actual)
    return dict(max_abs=float(error.max()), rmse=float(np.sqrt(np.mean(error**2))),
                exact=expected.tobytes() == actual.tobytes(),
                close=bool(np.allclose(expected, actual, rtol=1e-4, atol=1e-5)))


def adapter_identity(path):
    # Only run on trusted, locally built adapters.
    linked = subprocess.check_output(["ldd", str(path)], text=True)
    libraries = {}
    for line in linked.splitlines():
        lib, sep, dest = line.strip().partition(" => ")
        if sep and lib.startswith("libggml"):
            libraries[lib] = ledger.fingerprint(dest.rsplit(" (", 1)[0])
    if not libraries:
        raise ValueError("expected shared GGML dependencies")
    return dict(binary=ledger.fingerprint(path), libraries=libraries)


def run(args, directory):
    workers = len(os.sched_getaffinity(0))
    os.environ.update(CK_NUM_THREADS=str(workers), OMP_NUM_THREADS=str(workers),
                      OMP_PLACES="threads", OMP_PROC_BIND="close", OMP_DYNAMIC="FALSE")
    h, g, n, past, d = args.heads, args.kv_heads, args.rows, args.past, args.dim
    total = past + n
    rng = np.random.default_rng(args.seed)
    q = rng.standard_normal((h, n, d), dtype=np.float32)
    k, v = (rng.standard_normal((g, total, d), dtype=np.float32).astype(np.float16)
            for _ in range(2))
    capacity = ((total + args.kv_alignment - 1) // args.kv_alignment) * args.kv_alignment
    if capacity != total:
        pad = ((0, 0), (0, capacity - total), (0, 0))
        k, v = np.pad(k, pad), np.pad(v, pad)
    inputs = directory / "qkv.bin"
    with inputs.open("wb") as f:
        for data in (q, k, v):
            data.tofile(f)
    binaries = {"llama.cpp": args.llama.resolve(), "ik_llama.cpp": args.ik.resolve()}
    identity = ledger.host()
    identity.update(omp_placement="threads/close", capacity=capacity, heads=h, kv_heads=g, rows=n, past=past, dim=d, seed=args.seed,
                    inputs=ledger.fingerprint(inputs), library=ledger.fingerprint(args.library),
                    adapters={name: adapter_identity(path) for name, path in binaries.items()},
                    runner=ledger.fingerprint(Path(__file__)), workers=workers)
    auto = load_functions(args.library)[3]
    out = np.empty_like(q)
    scratch = np.empty(2*h*d, dtype=np.float32)
    # The map can admit the 16-worker cooperative route for 4096 queries.
    space = np.empty(33554432 + 63, dtype=np.uint8)
    params = (ptr(q, ct.c_float), ptr(k, ct.c_uint16), ptr(v, ct.c_uint16),
              ptr(out, ct.c_float), h, g, n, past, capacity, d, d, 3,
              ptr(scratch, ct.c_float), scratch.nbytes, ct.c_void_p((space.ctypes.data+63) & ~63),
              33554432, 24, 4, 256, 4096, 8192, 16, 128, 4)
    samples = {name: [] for name in ledger.RIVALS}
    checks = {name: [] for name in ledger.RIVALS}
    expected = None
    order = list(ledger.RIVALS)
    for trial in range(args.rounds):
        for name in order:
            if name == "cke":
                if auto(*params):
                    raise RuntimeError("CKE warmup failed")
                out.fill(np.nan)
                start = time.perf_counter()
                status = auto(*params)
                elapsed = time.perf_counter() - start
                if status or not np.isfinite(out).all():
                    raise ValueError("invalid CKE output")
                if expected is None:
                    expected = out.copy()
                actual = out
            else:
                output = directory / f"{name}-{trial}.bin"
                cmd = [str(binaries[name]), *map(str, (h, g, n, capacity, d, workers, 1, 1)),
                       str(inputs), str(output), str(past)]
                result = json.loads(subprocess.check_output(cmd, text=True))
                if (result["runtime"], result["heads"], result["kv_heads"], result["query_tokens"],
                    result["context_tokens"], result["head_dim"], result["threads"]) != (
                        name, h, g, n, capacity, d, workers):
                    raise ValueError("reference identity or geometry mismatch")
                elapsed = result["seconds"]
                actual = np.fromfile(output, dtype=np.float32).reshape(n, h, d).transpose(1, 0, 2)
                output.unlink()
            samples[name].append(elapsed)
            checks[name].append(compare(expected, actual))
        order = order[1:] + order[:1]
    verified = all(row["exact" if name == "cke" else "close"]
                   for name, rows in checks.items() for row in rows)
    key = ledger.save(args.family, "causal_gqa_f16", identity, samples, checks,
                      verified=verified, path=args.database)
    if __package__:
        from .runtime_qualification import runtime_gate
    else:
        from runtime_qualification import runtime_gate
    gate = runtime_gate(samples, verified, ledger.RIVALS[1:])
    print(json.dumps(dict(id=key, qualification=gate, family=args.family, rows=n, past=past, capacity=capacity,
                          errors={k: v[0] for k, v in checks.items()},
                          **ledger.summarize(samples, verified)), allow_nan=False))
    if not verified:
        raise SystemExit("numerical mismatch recorded without a performance verdict")
    if args.require_qualified and gate['status'] != 'within_5pct':
        raise SystemExit("paired runtime gate failed")
    if args.require_target and ledger.summarize(samples, verified)["verdict"] != "within_5pct":
        raise SystemExit("performance target not met")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("llama", "ik", "library"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--database", type=Path, default=ledger.database())
    parser.add_argument("--kv-alignment", type=int, choices=(1, 64, 128, 256), default=1)
    parser.add_argument("--require-qualified", action="store_true",
                        help="Require calibration and holdout against both references.")
    parser.add_argument("--require-target", action="store_true",
                        help="Fail if either verified rival is over 5 percent faster by latency ratio.")
    parser.add_argument("--family", required=True, help="Geometry label only, no model weights loaded")
    for name, default in (("heads", 24), ("kv-heads", 4), ("dim", 256), ("rows", 512),
                          ("past", 0), ("rounds", 6), ("seed", 42)):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.heads, args.kv_heads, args.rows, args.dim, args.rounds) < 1 or (
            args.past < 0 or args.heads % args.kv_heads or args.dim % 16):
        parser.error("invalid GQA geometry or round count")
    with tempfile.TemporaryDirectory() as folder:
        run(args, Path(folder))


if __name__ == "__main__":
    main()
