"""Measure warm serial Q5_K GEMV, including FP32 input quantization."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.plan_cpu_placement import discover, placements
from benchmarks.sweep_projection_contracts import blocks
from version.v8.scripts.performance_planner_v8 import verified_arm_gemv


def load(builds, geometry):
    functions, identity = {}, {}
    for route in geometry["compiled_paths"]:
        variant = route["build"]
        if variant not in ("generic", "strided", "sdot"):
            raise ValueError("unknown Q5_K build")
        path = builds / variant / "libckernel_engine.so"
        lib = ct.CDLL(str(path.resolve()))
        lib.ck_q5_k_provider_name.restype = ct.c_char_p
        name = lib.ck_q5_k_provider_name().decode()
        if name != route["provider"] or name in functions:
            raise ValueError(f"unexpected {variant} provider {name}, check build flags and debug overrides")
        fn = lib.gemv_q5_k
        fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2
        fn.restype = None
        functions[name] = fn
        identity[name] = dict(build=variant, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              flags=(path.parent / ".ck_build_flags").read_text().splitlines())
    return functions, identity


def measure(functions, geometry, m, k, iters):
    trials = {name: [] for name in functions}
    for seed in (26, 27):
        rng = np.random.default_rng(seed)
        w, _ = blocks(np.empty((m, k), dtype=np.float32), "q5_k", rng)
        # Non-dyadic inputs and distinct per-block scales expose reassociation.
        w[:, :4] = rng.uniform(.0001, .002, (len(w), 2)).astype("<f2").view("u1")
        x = rng.standard_normal(k).astype("f4")
        outputs = {name: np.full(m, np.nan, dtype="f4") for name in functions}
        times = {name: [] for name in functions}
        args = {name: (y.ctypes.data, w.ctypes.data, x.ctypes.data, m, k)
                for name, y in outputs.items()}
        names = list(functions)
        for i in range(iters + 1):
            for name in names:
                fn, argv = functions[name], args[name]
                start = perf_counter_ns()
                fn(*argv)
                elapsed = perf_counter_ns() - start
                if i:
                    times[name].append(elapsed)
            names = names[1:] + names[:1]
        ref = outputs[geometry["reference"]]
        for name, y in outputs.items():
            if not np.isfinite(y).all():
                raise ValueError(f"nonfinite output from {name}")
            trials[name].append(dict(seed=seed, samples_ns=times[name],
                                     exact=y.tobytes() == ref.tobytes(),
                                     max_abs=float(np.max(abs(y.astype(float) - ref)))))
    return dict(shape=dict(m=m, k=k), workers=1, trials=trials,
                recommendation=verified_arm_gemv(geometry, trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--m", type=int, default=1024)
    parser.add_argument("--k", type=int, nargs="+", default=[1024, 3584, 4096])
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    source = ROOT / "version/v8/kernel_maps/gemv_q5_k.json"
    kernel = json.loads(source.read_text())
    geo = kernel["execution_geometry"]
    if (args.iters < 3 or args.m < 1 or
            any(k <= 0 or k % kernel["constraints"]["alignment"]["K"] or
                k > geo["max_k"] or k * args.m > 2**25 for k in args.k)):
        parser.error("need >=3 samples, positive M, K aligned to 256 up to 32768 and M*K <= 2^25")
    # Linux AT_HWCAP (16), AArch64 HWCAP_ASIMDDP (bit 20).
    if (sys.platform != "linux" or platform.machine() not in ("aarch64", "arm64")
            or not ct.CDLL(None).getauxval(16) & (1 << 20)):
        parser.error("requires Linux AArch64 dot product support")
    functions, builds = load(args.builds, geo)
    allowed = os.sched_getaffinity(0)
    cores = discover(Path("/sys/devices/system/cpu"), allowed)
    singles = {ids[0] for ids in placements(cores, singles=True) if len(ids) == 1}
    report = dict(advisory_only=True, kernel=kernel["id"], geometry=geo, builds=builds, runs=[])
    mismatches = []
    try:
        for core in cores:
            cpu = core["cpu"]
            if cpu in singles:
                os.sched_setaffinity(0, {cpu})
                cases = [measure(functions, geo, args.m, k, args.iters) for k in args.k]
                report["runs"].append(dict(core=core, cases=cases))
                for case in cases:
                    rec = case["recommendation"]
                    if "byte mismatch" in rec["rejected"].values():
                        mismatches.append((cpu, case["shape"]))
                    print(cpu, case["shape"], rec["provider"], round(rec["holdout_speedup"], 3))
    finally:
        os.sched_setaffinity(0, allowed)
    if not report["runs"]:
        raise ValueError("no CPU placements")
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.require_parity and mismatches:
        raise SystemExit(f"Q5_K generic parity failed at {mismatches}")


if __name__ == "__main__":
    main()
