"""Collect a three-build, single-request CPU comparison using replay_pp128.cpp.

Pass absolute paths to two fresh, trusted CKE bundles generated from the same
GGUF, in chronological order. Run under taskset with twelve physical cores.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import tempfile
import time

import numpy as np


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def busy_seconds(cpus):
    ticks = 0
    for line in Path("/proc/stat").read_text().splitlines():
        name, *fields = line.split()
        if name in cpus:
            ticks += sum(int(fields[i]) for i in (0, 1, 2, 5, 6, 7))
    return ticks / os.sysconf("SC_CLK_TCK")


def child_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def positive_count(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def memory_snapshot(installed_gb=None, populated_dimms=None, channels=None, configured_mt_s=None):
    """Caller supplies firmware details. Do not infer clock rates from SPD labels."""
    total = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                 if line.startswith("MemTotal:"))
    return dict(os_memtotal_kib=int(total.split()[1]), installed_gb=installed_gb,
                populated_dimms=populated_dimms, channels=channels,
                configured_mt_s=configured_mt_s)


def run(exe, paths, output, wait_idle=False, *, memory=None):
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) != 12:
        raise ValueError("pin twelve logical CPUs, one per physical core")
    if output.exists():
        raise FileExistsError(output)
    cpus = {f"cpu{i}" for i in cores}
    engines = list(paths)
    result = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  memory=memory if memory is not None else memory_snapshot(),
                  affinity=cores, gguf=paths["llama"].name,
                  gguf_sha256=digest(paths["llama"]), bundles={}, trials=[])
    for name in ("earlier", "later"):
        result["bundles"][name] = {f: digest(paths[name] / f) for f in
                                   ("weights.bump", "libmodel.so", "libckernel_engine.so")}
    with tempfile.TemporaryDirectory() as folder:
        for order in itertools.permutations(engines):
            trial = dict(order=order, timing={}, comparison={})
            arrays = {}
            for name in order:
                artifact = Path(folder) / (name + ".f32")
                env = dict(os.environ, CK_NUM_THREADS="12", OMP_NUM_THREADS="12" if name == "llama" else "1")
                if wait_idle:
                    deadline = time.monotonic() + 900
                    while time.monotonic() < deadline:
                        start = busy_seconds(cpus)
                        time.sleep(2)
                        if busy_seconds(cpus) - start < 1:
                            break
                    else:
                        raise TimeoutError("selected CPUs still busy after 15 minutes")
                start = time.monotonic()
                other = busy_seconds(cpus) - child_seconds()
                command = [exe, "llama" if name == "llama" else "cke", paths[name], artifact]
                proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
                busy = busy_seconds(cpus) - child_seconds() - other
                elapsed = time.monotonic() - start
                if proc.returncode:
                    raise RuntimeError(f"{name} failed: {proc.stderr[-1500:]}")
                line, = [line for line in proc.stdout.splitlines() if line.startswith("PP128 ")]
                _, pp, tg, vocab = line.split()
                trial["timing"][name] = dict(prefill_ms=float(pp), decode8_ms=float(tg),
                                             other_cpu_cores_estimate=round(max(0, busy) / elapsed, 3))
                arrays[name] = np.fromfile(artifact, dtype=np.float32).reshape(9, int(vocab))
                if not np.isfinite(arrays[name]).all():
                    raise ValueError("non-finite logits")
                artifact.unlink()
            for name in ("earlier", "later"):
                a, b = arrays[name], arrays["llama"]
                if a.shape != b.shape:
                    raise ValueError("different vocabularies")
                trial["comparison"][name] = dict(
                    differing_rows=np.flatnonzero(a.argmax(axis=1) != b.argmax(axis=1)).tolist(),
                    top1_matches=int(np.sum(a.argmax(axis=1) == b.argmax(axis=1))),
                    max_abs=float(np.max(np.abs(a - b))),
                    same_bytes=a.tobytes() == b.tobytes())
            result["trials"].append(trial)
            print(trial, flush=True)
    for name in engines:
        for key, tokens in (("prefill_ms", 128), ("decode8_ms", 8)):
            rates = [1000 * tokens / t["timing"][name][key] for t in result["trials"]]
            print(name, key, "tok/s median, min, max", statistics.median(rates), min(rates), max(rates))
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "earlier", "later", "llama", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--wait-idle", action="store_true", help="require <0.5 busy cores for 2 s before each process")
    parser.add_argument("--installed-gb", type=positive_count, help="installed capacity in GB")
    parser.add_argument("--populated-dimms", type=positive_count, help="number of installed DIMMs")
    parser.add_argument("--channels", type=positive_count, help="active 64-bit memory channels")
    parser.add_argument("--configured-mt-s", type=positive_count, help="verified running transfer rate")
    args = parser.parse_args()
    memory = memory_snapshot(args.installed_gb, args.populated_dimms, args.channels, args.configured_mt_s)
    run(args.exe.resolve(), {name: getattr(args, name).resolve()
                             for name in ("earlier", "later", "llama")}, args.output, args.wait_idle, memory=memory)
