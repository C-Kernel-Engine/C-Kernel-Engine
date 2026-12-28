"""Measure Q5_K job geometry and Q4_K placement for one lowered prefill."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

from plan_cpu_placement import discover, placements
from plan_q6_prefill import bench, digest, target
from sweep_projection_contracts import blocks
from version.v8.scripts.performance_planner_v8 import (
    MIXED_PREFILL, mixed_geometry, mixed_shapes, q4_geometry_header, q5_geometry_header,
    rank_providers, verified_mixed_schedule,
)
from version.v8.scripts.xray_performance_attribution_v8 import _rows, check_call_coverage


def replay(args, cases, engine, lib):
    """Compile the exact proposal. Remove failed shapes and recheck the final header."""
    routes = [case for case in cases if case["decision"]["selected"] != "default"]
    while routes:
        q4, q5 = [], []
        for case in routes:
            plan = case["plan"]
            key = (*plan["shape"], plan["workers"])
            if plan["kind"] == "q4_k":
                q4.append(key)
            else:
                q5.append((*key, *schedules(plan)[case["decision"]["selected"]]))
        text = (q4_geometry_header(q4) if q4 else "") + (q5_geometry_header(q5) if q5 else "")
        approved = []
        with tempfile.TemporaryDirectory(dir=engine.parent) as tmp:
            header, so = Path(tmp)/"geometry.h", Path(tmp)/"planned.so"
            header.write_text(text)
            subprocess.run([bench._compiler(), "-O3", "-march=native", "-shared", "-fPIC",
                            "-DCK_MIXED_PREFILL_PROBE", "-include", str(header),
                            "-Iinclude", "-Iversion/v8/src", "version/v8/src/ck_parallel_prefill_v8.c",
                            "-L"+str(engine.parent), "-Wl,-rpath,"+str(engine.parent),
                            "-lckernel_engine", "-lpthread", "-lm", "-o", str(so)],
                           cwd=bench.ROOT, check=True)
            compiled = bind(so)
            for case in routes:
                expected = schedules(case["plan"])[case["decision"]["selected"]]
                trials = [measure(lib, case["plan"], seed, args.iters, compiled, expected)
                          for seed in (args.seed+2, args.seed+3)]
                decision = verified_mixed_schedule(trials)
                case.setdefault("replays", []).append(dict(sha256=digest(header), runs=trials,
                                                           decision=decision))
                if decision["selected"] == "compiled":
                    approved.append(case)
            if len(approved) == len(routes):
                return text
        routes = approved
    return None


def bind(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.ck_mixed_probe_path.restype = ct.c_char_p
    lib.ck_mixed_probe_reset.argtypes = [ct.c_int]*2
    lib.ck_mixed_probe_reset.restype = None
    lib.ck_q5_k_prepare_expanded_weight.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    lib.ck_parallel_prefill_shutdown.restype = None
    lib.quantize_batch_q8_k.restype = None
    return lib


def schedules(plan):
    if plan["kind"] == "q4_k":
        return {"default": (0, 0), **({"x16_4m": (16, 0)} if plan["probe_x16"] else {})}
    options = {"default": (64, 0)}
    for tile in plan.get("ranked", []):
        width = tile["columns"]
        for parallel in (0, 1):
            if (width, parallel) != (64, 0):
                options[f"n{width}_parallel{parallel}"] = (width, parallel)
    return options


def measure(lib, plan, seed, iters, compiled=None, expected=None):
    kind = plan["kind"]
    m, n, k = plan["shape"]
    rng = np.random.default_rng(seed)
    q5 = kind == "q5_k"
    a = rng.standard_normal((m, k), dtype=np.float32)
    if not q5:
        packed = np.empty((m, k//256, 292), dtype="u1")
        lib.quantize_batch_q8_k(ct.c_void_p(a.ctypes.data), ct.c_void_p(packed.ctypes.data), m, k)
        a = packed
    b = blocks(np.empty((n, k), dtype="f4"), kind, rng)[0]
    out = np.empty(m*n+2, dtype="f4")
    # Match the kernel map's 64-byte scratch alignment with guards on both sides.
    storage = np.empty(plan["scratch_bytes"]+191, dtype="u1")
    offset = -storage.ctypes.data % 64
    scratch = storage[offset:offset+plan["scratch_bytes"]+128]
    call = (a.ctypes.data, b.ctypes.data, None, out[1:].ctypes.data, m, n, k)
    types = [ct.c_void_p]*4 + [ct.c_int]*3
    options = schedules(plan)
    if compiled is not None:
        options = {"default": options["default"], "compiled": expected}
    if q5:
        types += [ct.c_void_p, ct.c_size_t]
        call += (scratch[64:].ctypes.data, plan["scratch_bytes"])
    functions = {}
    for model in ([lib, compiled] if compiled else [lib]):
        if q5 and not model.ck_q5_k_prepare_expanded_weight(b.ctypes.data, n, k):
            raise RuntimeError("Q5_K weight preparation unavailable")
        fn = getattr(model, MIXED_PREFILL[kind][0])
        fn.argtypes = types
        fn.restype = None
        functions[model] = fn
    samples = {key: [] for key in options}
    active = {}
    randomizer = random.Random(seed)
    order = list(options)
    reference = None
    paths = {}
    first_ms = {}
    for i in range(iters+1):
        if i:
            randomizer.shuffle(order)
        for key in order:
            model = compiled if key == "compiled" else lib
            fn = functions[model]
            model.ck_mixed_probe_reset(*(options[key] if key != "compiled" else (0, 0)))
            out.fill(np.nan)
            out[0] = out[-1] = -1234567
            scratch.fill(0xA5)
            start = time.perf_counter_ns()
            fn(*call)
            ms = (time.perf_counter_ns()-start)/1e6
            path = model.ck_mixed_probe_path()
            workers = model.ck_mixed_probe_active()
            if q5 and (model.ck_mixed_probe_columns(), model.ck_mixed_probe_parallel()) != options[key]:
                raise RuntimeError("Q5_K geometry did not reach native dispatch")
            if not path or workers < 1 or (q5 and path != b"prepared_q5_m4"):
                raise RuntimeError("dispatcher fell back outside the measured route")
            if not q5 and key != "default" and path != b"avx512_vnni_x16_4m":
                if not i and not compiled:
                    # The existing map already owns this shape, or packing was unavailable.
                    continue
                raise RuntimeError("Q4_K candidate did not reach native dispatch")
            if reference is None:
                reference = out[1:-1].copy()
            if paths.setdefault(key, path.decode()) != path.decode() or active.setdefault(key, workers) != workers:
                raise RuntimeError("dispatch changed during measurement")
            if (not np.isfinite(out).all() or not (out[[0, -1]] == -1234567).all()
                    or not (scratch[:64] == 0xA5).all() or not (scratch[-64:] == 0xA5).all()
                    or not np.array_equal(out[1:-1].view("u4"), reference.view("u4"))):
                raise AssertionError(f"invalid output or guard for {key}")
            if i:
                samples[key].append(ms)
            else:
                first_ms[key] = ms
        if not i:
            order = list(paths)
            samples = {key: [] for key in order}
    for model in functions:
        model.ck_parallel_prefill_shutdown()
    return dict(seed=seed, exact=True, route=paths, active=active, first_ms=first_ms, ms=samples,
                reference_sha256=hashlib.sha256(reference).hexdigest())


def worker(args, shapes):
    cpus = sorted(os.sched_getaffinity(0))
    if cpus != args.worker or len(cpus) < 2:
        raise ValueError("need a complete physical mask with at least two workers")
    os.environ.update(CK_NUM_THREADS=str(len(cpus)), OMP_NUM_THREADS="1")
    host = target()
    if host["overrides"] or any(k.startswith(("CK_Q4K_", "CK_DISABLE_Q4K_", "CK_FORCE_Q4K_",
                                              "CK_DEBUG_Q5K_")) for k in os.environ):
        raise ValueError("clear dispatch overrides before measuring")
    l2 = [c["size"] for c in host["caches"] if c["level"] == "2" and c["type"] != "Instruction"]
    if not l2:
        raise ValueError("missing L2 topology")
    capacity = min(int(s[:-1])*{"K": 1024, "M": 1024**2}[s[-1]] for s in l2)
    engine = args.lib.with_name("libckernel_engine.so")
    lib = bind(args.lib)
    lib.ck_set_num_threads(len(cpus))
    lib.ck_parallel_prefill_init()
    lib.ck_q5_k_prepared_block_size.restype = ct.c_size_t
    if lib.ck_q5_k_prepared_block_size() != 276:
        raise RuntimeError("prepared ABI changed")
    cases = []
    for shape, calls in shapes.items():
        plan = mixed_geometry(*shape, len(cpus), capacity)
        if (plan["equivalent_ops"] > 16_000_000_000 or shape[2]*shape[3] > 32_000_000
                or plan["output_bytes"] + plan["activation_bytes"] > 256 << 20):
            raise ValueError("projection exceeds local probe budget")
        if plan["kind"] == "q4_k":
            plan["probe_x16"] = bool(args.q4_x16 and not plan["residual_rows"] and shape[1] >= 16
                                      and len(cpus) <= 24 and lib.ck_q4k_packed_vnni_x16_available())
        runs = [measure(lib, plan, seed, args.iters) for seed in (args.seed, args.seed+1)]
        cases.append(dict(plan=plan, calls=calls, runs=runs, decision=verified_mixed_schedule(runs)))
    header = replay(args, cases, engine.resolve(), lib) if args.header else None
    return dict(cpus=cpus, host=host, engine=digest(engine), probe=digest(args.lib), cases=cases,
                verified_header=header)


def summarize(runs):
    """Compare the unmodified dispatchers on identical inputs across masks."""
    if not runs or len({tuple(r["cpus"]) for r in runs}) != len(runs):
        raise ValueError("need distinct placements")
    def identity(run):
        return (run["engine"], run["probe"], [
            (c["plan"]["kind"], c["plan"]["shape"], c["calls"],
             [(r["seed"], r["reference_sha256"]) for r in c["runs"]]) for c in run["cases"]])
    if any(identity(run) != identity(runs[0]) for run in runs):
        raise ValueError("different builds, calls or default output bytes across masks")
    for run in runs:
        run["weighted_default_ms"] = [
            sum(len(c["calls"])*median(c["runs"][i]["ms"]["default"]) for c in run["cases"])
            for i in (0, 1)]
    return min(runs, key=lambda r: r["weighted_default_ms"][0])["cpus"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--call-ir", type=Path, required=True)
    p.add_argument("--rows", type=int, required=True, help="actual batched row count in this prefill")
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ck-profile", type=Path)
    p.add_argument("--ck-wall-ms", type=float)
    p.add_argument("--placement", action="store_true", help="also test individual LLC and core classes")
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--q4-x16", action="store_true", help="also test eligible AVX-512 VNNI panels")
    p.add_argument("--header", type=Path, help="recompile and verify a local geometry proposal")
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--worker", nargs="+", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.out.resolve() in {p.resolve() for p in (args.call_ir, args.lib, args.ck_profile) if p}:
        p.error("report must not overwrite an input")
    if args.header and (args.placement or args.header.exists()
                        or args.header.resolve() == args.out.resolve()):
        p.error("header requires a new path and one pinned placement")
    if args.iters < 10 or (args.ck_profile is None) != (args.ck_wall_ms is None):
        p.error("need ten rounds and both or neither profile arguments")
    ir = json.loads(args.call_ir.read_text())
    shapes = mixed_shapes(ir, args.rows)
    if args.worker:
        print(json.dumps(worker(args, shapes)))
        return
    report = dict(schema="cke.mixed_prefill.v1", advisory=True, ir_sha256=digest(args.call_ir))
    if args.ck_profile:
        rows = _rows(args.ck_profile, "prefill")
        check_call_coverage(rows, ir, "prefill")
        rank_providers(ir["operations"], rows, args.ck_wall_ms, 2)
        timers = {r["call_idx"]: r["time_us"]/1000 for r in rows}
        report["trace"] = dict(sha256=digest(args.ck_profile), wall_ms=args.ck_wall_ms,
                               shapes=sorted([dict(shape=key, calls=ids, ms=sum(timers[i] for i in ids))
                                              for key, ids in shapes.items()], key=lambda x: -x["ms"]))
    cores = discover(Path("/sys/devices/system/cpu"), os.sched_getaffinity(0))
    masks = placements(cores) if args.placement else [tuple(c["cpu"] for c in cores)]
    runs = []
    for mask in masks:
        if len(mask) < 2:
            continue
        cmd = ["taskset", "-c", ",".join(map(str, mask)), sys.executable, *sys.argv,
               "--worker", *map(str, mask)]
        runs.append(json.loads(subprocess.check_output(cmd, text=True)))
    report["fastest_calibration_cpus"] = summarize(runs)
    report["fastest_holdout_cpus"] = min(runs, key=lambda r: r["weighted_default_ms"][1])["cpus"]
    for run in runs:
        run["additional_x16_bytes_upper_bound"] = sum(
            c["plan"]["vnni_panels"][1]["prepared_bytes"] * len(c["calls"])
            for c in run["cases"] if c["decision"]["selected"] == "x16_4m")
    report["placements"] = runs
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    if args.header and runs[0]["verified_header"]:
        with args.header.open("x") as out:
            out.write(runs[0]["verified_header"])
    print("Advisory projection measurements", args.out)


if __name__ == "__main__":
    main()
