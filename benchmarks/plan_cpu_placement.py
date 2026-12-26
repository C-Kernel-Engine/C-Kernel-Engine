"""Compare CPU affinity masks using CKE's existing Q6 and streaming probes."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def discover(root, allowed):
    """Use one allowed thread per physical core. Core IDs can repeat across clusters."""
    cores = []
    seen = set()
    for cpu in sorted(allowed):
        base = root / f"cpu{cpu}"
        siblings = read(base / "topology/thread_siblings_list")
        if not siblings:
            raise ValueError(f"CPU {cpu} has no sibling topology")
        if siblings in seen:
            continue
        seen.add(siblings)
        caches = {}
        for index in (base / "cache").glob("index*"):
            if read(index / "type") in ("Data", "Unified"):
                caches[read(index / "level")] = dict(size=read(index / "size"),
                                                     shared=read(index / "shared_cpu_list"))
        midr = read(base / "regs/identification/midr_el1")
        cores.append(dict(cpu=cpu, siblings=siblings, caches=caches,
                          midr=midr, core_type=read(base / "topology/core_type"),
                          max_khz=read(base / "cpufreq/cpuinfo_max_freq"),
                          capacity=read(base / "cpu_capacity")))
    return cores


def placements(cores, singles=False):
    """Explore individual clusters, whole LLCs, equal classes and the full set."""
    groups = {}
    for core in cores:
        cpu = core["cpu"]
        caches = core["caches"]
        llc = caches.get("3", {}).get("shared")
        # MIDR implementer and part, excluding stepping and revision.
        kind = (hex(int(core["midr"], 16) & 0xff00fff0) if core["midr"]
                else core["core_type"] or core["max_khz"] or "unknown")
        tier = (kind, caches.get("2", {}).get("size"))
        keys = [("all",), ("class", tier)]
        if llc:
            keys += [("llc", llc), ("cluster", tier, llc)]
        for key in keys:
            groups.setdefault(key, []).append(cpu)
    masks = {tuple(sorted(ids)) for ids in groups.values()}
    if singles:
        masks.update((min(ids),) for key, ids in groups.items() if key[0] in ("cluster", "class"))
    return sorted(masks, key=lambda ids: (len(ids), ids))


def summarize_masks(runs):
    if not runs or len({tuple(run["cpus"]) for run in runs}) != len(runs):
        raise ValueError("expected distinct CPU masks")
    shapes = [case["plan"]["shape"] for case in runs[0]["cases"]]
    if not shapes:
        raise ValueError("missing projections")
    for run in runs:
        if [case["plan"]["shape"] for case in run["cases"]] != shapes:
            raise ValueError("incompatible projection shapes")
        for first, case in zip(runs[0]["cases"], run["cases"]):
            if (not case["row_byte_exact"] or not first["row_reference_sha256"]
                    or first["row_reference_sha256"] != case["row_reference_sha256"]):
                raise ValueError(f"Q6 output changed on CPUs {run['cpus']}")
    result = []
    for i, shape in enumerate(shapes):
        def elapsed(run):
            return run["cases"][i]["measurements"]["default"]["median_ms"]
        fastest = min(runs, key=elapsed)
        result.append(dict(shape=shape, fastest_observed_cpus=fastest["cpus"],
                           median_ms=elapsed(fastest)))
    return result


def measure(args):
    # Import after setting affinity in a fresh process. Topology and worker
    # pools are cached for the lifetime of a CKE process.
    import plan_q6_prefill as q6
    cpus = sorted(os.sched_getaffinity(0))
    if cpus != args.worker:
        raise ValueError("incomplete worker affinity")
    root = q6.ROOT / "build"
    engine, shim = root / "libckernel_engine.so", root / "q6_plan_dispatch.so"
    os.environ.update(CK_NUM_THREADS=str(len(cpus)), OMP_NUM_THREADS="1")
    target = q6.target()
    model, fn = q6.bench._bind_dispatch(engine, shim, len(cpus))
    rates = q6.read_rates(model, len(cpus), {"stream": 128 << 20})["stream"]
    args.share = None
    cases = [q6.observe(args, q6.q6_prefill(m, 1024, 1024), model, fn) for m in (1, 16)]
    return dict(cpus=cpus, target=target, stream_samples_gbs=rates, stream_median_gbs=median(rates),
                provider=q6.bench._q6_provider_name(engine), engine_sha256=q6.digest(engine),
                dispatcher_sha256=q6.digest(shim), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory", action="store_true", help="list masks without loading the runtime")
    parser.add_argument("--singles", action="store_true", help="include one CPU per core class and L3 combination")
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--iters", type=int, default=11)
    parser.add_argument("--worker", nargs="+", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.iters < 3:
        parser.error("at least three samples required")
    if args.worker:
        if len(args.worker) > 64:
            parser.error("worker count exceeds the CKE thread limit")
        print(json.dumps(measure(args)))
        return
    if not hasattr(os, "sched_getaffinity"):
        parser.error("requires Linux affinity and sysfs")
    allowed = sorted(os.sched_getaffinity(0))
    cores = discover(Path("/sys/devices/system/cpu"), allowed)
    masks = placements(cores, args.singles)
    report = dict(stream_bytes_requested=128 << 20, schema="cke.cpu.placement.v1", advisory_only=True, allowed=allowed,
                  cores=cores, masks=masks, seed=args.seed, iters=args.iters)
    if not args.inventory:
        if any(len(mask) > 64 for mask in masks):
            parser.error("limit affinity to at most 64 physical cores with taskset")
        if os.environ.get("CK_THREAD_AFFINITY"):
            parser.error("unset CK_THREAD_AFFINITY to compare process masks")
        order = masks.copy()
        random.Random(args.seed).shuffle(order)
        runs = []
        for mask in order:
            cmd = ["taskset", "-c", ",".join(map(str, mask)), sys.executable, __file__,
                   "--out", str(args.out), "--seed", str(args.seed), "--iters", str(args.iters),
                   "--worker", *map(str, mask)]
            run = json.loads(subprocess.check_output(cmd, text=True))
            if run["cpus"] != list(mask):
                raise ValueError("worker did not measure the requested mask")
            runs.append(run)
            print(mask, round(run["stream_median_gbs"], 2), "GB/s",
                  [round(c["measurements"]["default"]["median_ms"], 4) for c in run["cases"]], "ms")
        if len({(r["engine_sha256"], r["dispatcher_sha256"], r["provider"]) for r in runs}) != 1:
            raise ValueError("provider or build changed across masks")
        report.update(runs=runs, observations=summarize_masks(runs))
    import plan_q6_prefill as q6
    q6.save(args.out, report)


if __name__ == "__main__":
    main()
