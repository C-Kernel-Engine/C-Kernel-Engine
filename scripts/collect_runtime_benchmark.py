"""Collect one pinned Linux benchmark series. Run on the target, outside PR CI."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time


def collect(args):
    cpus = sorted(set(int(cpu) for cpu in args.cpus.split(",")))
    if not set(cpus) <= os.sched_getaffinity(0):
        raise ValueError("requested CPUs are outside process affinity")
    topology = Path("/sys/devices/system/cpu")
    cores = set()
    for cpu in cpus:
        info = topology / f"cpu{cpu}/topology"
        cores.add(tuple((info / field).read_text().strip() for field in ("physical_package_id", "core_id")))
    if len(cores) != len(cpus):
        raise ValueError("select one hardware thread per physical core")
    os.sched_setaffinity(0, cpus)
    cpuinfo = Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
    cpuinfo = dict(line.split(":", 1) for line in cpuinfo if ":" in line)
    cpuinfo = {k.strip(): v.strip() for k, v in cpuinfo.items()}
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.repeats < 3 or args.warmups < 1:
        raise ValueError("provide a command, at least three runs and one warmup")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("collect from a clean checkout; write evidence outside the checkout")
    env = dict(os.environ)
    thread_env = {k: str(len(cpus)) for k in ("CK_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    env.update(thread_env)
    workload_sha256 = hashlib.sha256(Path(args.workload_manifest).read_bytes()).hexdigest()
    result = dict(schema=1, cpu=cpuinfo.get("model name") or platform.machine(),
                  isa=cpuinfo.get("flags", cpuinfo.get("Features", "")), kernel=platform.release(),
                  physical_cores=len(cores), cpus=cpus, thread_env=thread_env, command=command,
                  revision=revision, workload_sha256=workload_sha256, backend=args.backend,
                  started=datetime.now(timezone.utc).isoformat(), warmups=args.warmups, runs=[])
    for i in range(args.warmups + args.repeats):
        start = time.monotonic_ns()
        proc = subprocess.run(command, env=env, stdout=subprocess.PIPE, check=True)
        elapsed = (time.monotonic_ns() - start) / 1e6
        measurement = json.loads(proc.stdout)
        if measurement.get("backend") != args.backend:
            raise ValueError("benchmark selected a different backend")
        row = {k: measurement[k] for k in ("kernel_ms", "request_ms", "backend")}
        if not all(type(row[key]) in (int, float) and math.isfinite(row[key]) and row[key] > 0
                   for key in ("kernel_ms", "request_ms")):
            raise ValueError("benchmark must return finite positive timings")
        row.update(process_ms=elapsed, stdout_sha256=hashlib.sha256(proc.stdout).hexdigest())
        if i >= args.warmups:
            result["runs"].append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--workload-manifest", required=True, help="pinned workload description with input/weight hashes")
    parser.add_argument("--cpus", required=True, help="comma-separated logical CPUs on distinct physical cores")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    print(json.dumps(collect(parser.parse_args()), indent=2))
