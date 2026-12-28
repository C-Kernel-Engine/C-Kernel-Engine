"""Compare two CPU engine builds on one trusted generated v8 bundle (Linux)."""
import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np


def sibling_cpus(cpus, root=Path("/sys/devices/system/cpu")):
    """Return logical CPUs sharing a physical core outside the selected set."""
    siblings = set()
    for cpu in cpus:
        path = root / f"cpu{cpu}" / "topology/thread_siblings_list"
        if not path.is_file():
            return None
        for span in path.read_text().strip().split(","):
            limits = span.split("-")
            siblings.update(range(int(limits[0]), int(limits[-1]) + 1))
    return siblings - set(cpus)


def sibling_ticks(cpus):
    if not cpus:
        return None
    ticks = {}
    for row in Path("/proc/stat").read_text().splitlines():
        name, *values = row.split()
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in cpus:
            # Guest time already participates in user and nice.
            fields = list(map(int, values[:8]))
            ticks[name] = (sum(fields) - fields[3] - fields[4], sum(fields))
    if len(ticks) == len(cpus):
        return tuple(map(sum, zip(*ticks.values())))
    return None


def busy_fraction(before, after):
    if before is None or after is None or after[1] <= before[1]:
        return None
    return (after[0] - before[0]) / (after[1] - before[1])


def fingerprint(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def run(bundle, engine, prompt, decode, repeats, dest, profile):
    # Launch each engine in its own process. Check that the dynamic linker
    # actually honored the selection before attributing any timing.
    lib = c.CDLL(str(bundle / "libmodel.so"), mode=c.RTLD_GLOBAL)
    loaded = {Path(row.split(maxsplit=5)[-1]).resolve()
              for row in Path("/proc/self/maps").read_text().splitlines()
              if row.endswith("/libckernel_engine.so")}
    if loaded != {engine.resolve()}:
        raise RuntimeError(f"unexpected engine mapping: {loaded}")
    lib.ck_model_get_logits.restype = c.POINTER(c.c_float)
    lib.ck_model_decode.argtypes = [c.c_int32, c.POINTER(c.c_float)]
    ids = (c.c_int32 * (prompt + decode))(*(100 + i % 97 for i in range(prompt + decode)))
    if lib.ck_model_init_with_manifest(bytes(bundle / "weights.bump"), bytes(bundle / "weights_manifest.map")):
        raise RuntimeError("model init failed")
    try:
        runtime = c.CDLL(str(engine))
        if profile != "bundle":
            runtime.ck_set_strict_parity.argtypes = [c.c_int]
            runtime.ck_set_strict_parity.restype = None
            runtime.ck_set_strict_parity(int(profile == "strict"))
        strict = runtime.ck_strict_parity_enabled()
        vocab = lib.ck_model_get_vocab_size()
        if vocab < 197 or lib.ck_model_kv_cache_enable(prompt + decode):
            raise RuntimeError("unsupported vocabulary or context")
        siblings = sibling_cpus(os.sched_getaffinity(0))
        activity = []
        samples = []
        checks = []
        for rep in range(repeats + 1):
            lib.ck_model_kv_cache_reset()
            before = sibling_ticks(siblings)
            start = time.perf_counter_ns()
            if lib.ck_model_embed_tokens(ids, prompt):
                raise RuntimeError("prefill failed")
            prefill = time.perf_counter_ns() - start
            elapsed = 0
            for step in range(decode + 1):
                if step:
                    start = time.perf_counter_ns()
                    if lib.ck_model_decode(ids[prompt + step - 1], None):
                        raise RuntimeError("decode failed")
                    elapsed += time.perf_counter_ns() - start
                if lib.ck_model_get_active_tokens() != prompt + step:
                    raise RuntimeError("incorrect committed position")
                # Full-trace validation during warmup. Avoid scanning the vocabulary
                # between tokens of timed decode, then check its final row again.
                if not rep or step == decode:
                    row = np.ctypeslib.as_array(lib.ck_model_get_logits(), shape=(vocab,))
                    if not np.isfinite(row).all():
                        raise RuntimeError("nonfinite logit")
                    digest = hashlib.sha256(row).hexdigest()
                    if not rep:
                        checks.append(digest)
                    elif checks[-1] != digest:
                        raise RuntimeError("unstable final logits across repetitions")
            if rep:
                samples.append([prefill, elapsed])
                activity.append(busy_fraction(before, sibling_ticks(siblings)))
        if strict != runtime.ck_strict_parity_enabled():
            raise RuntimeError("arithmetic profile changed during replay")
        dest.write_text(json.dumps(dict(samples_ns=samples, logits=checks, strict=strict,
                                        sibling_cpus=sorted(siblings) if siblings is not None else None,
                                        sibling_busy_fraction=activity)))
    finally:
        lib.ck_model_free()


def compare(a, b, prompt, decode, limit):
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("invalid regression threshold")
    if any(len(x["logits"]) != decode + 1 for x in (a, b)):
        raise ValueError("incomplete logit trace")
    first = next((prompt + i for i, pair in enumerate(zip(a["logits"], b["logits"]))
                  if pair[0] != pair[1]), None)
    report = dict(first_different_committed_length=first, passed=first is None)
    # A positive speed ratio can be caused by a neighbor exiting mid-run.
    # This is a conservative screening rule, never a route promotion signal.
    siblings = a.get("sibling_cpus")
    if siblings == [] and b.get("sibling_cpus") == []:
        report["sibling_screen"] = "no_external_siblings"
    elif not siblings or siblings != b.get("sibling_cpus"):
        report["sibling_screen"] = "unknown"
    else:
        loads = [x.get("sibling_busy_fraction", []) for x in (a, b)]
        if any(len(values) != len(x["samples_ns"]) or
               any(v is None or not 0 <= v <= 1 for v in values)
               for values, x in zip(loads, (a, b))):
            report["sibling_screen"] = "unknown"
        else:
            report["sibling_screen"] = "busy" if any(max(v) > .05 for v in loads) else "quiet"
    report["passed"] &= report["sibling_screen"] in ("no_external_siblings", "quiet")
    for i, phase in enumerate(["prefill", "decode"] if decode else ["prefill"]):
        old, new = (median(row[i] for row in x["samples_ns"]) for x in (a, b))
        if min(old, new) <= 0:
            raise ValueError("missing elapsed time")
        report[phase] = dict(baseline_ns=old, candidate_ns=new, speedup=old/new)
        report["passed"] &= new <= old * (1 + limit)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--prompt", type=int, default=100)
    p.add_argument("--decode", type=int, default=32)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--max-regression", type=float, default=0.05)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--candidate-profile", choices=("bundle", "strict", "native"), default="bundle")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.prompt, args.repeats) < 1 or args.decode < 0 or args.prompt + args.decode > 2**31-1:
        p.error("invalid replay dimensions")
    bundle = args.bundle.resolve()
    if args.output.resolve() in {path.resolve() for path in (args.baseline, args.candidate,
            bundle/"libmodel.so", bundle/"weights.bump", bundle/"weights_manifest.map")}:
        p.error("report must be separate from the bundle")
    if not math.isfinite(args.max_regression) or args.max_regression < 0:
        p.error("invalid regression threshold")
    if args.child:
        run(bundle, args.baseline, args.prompt, args.decode, args.repeats, args.output, args.candidate_profile)
        return 0
    report = dict(prompt=args.prompt, decode_steps=args.decode, affinity=sorted(os.sched_getaffinity(0)),
                  workers=os.getenv("CK_NUM_THREADS"), max_regression=args.max_regression,
                  pattern="100 + (i % 97)", bundle={name: fingerprint(bundle/name)
                  for name in ("libmodel.so", "weights.bump", "weights_manifest.map")})
    with tempfile.TemporaryDirectory() as tmp:
        for role in ("baseline", "candidate"):
            engine = getattr(args, role).absolute()
            if engine.name != "libckernel_engine.so":
                p.error("provide paths to libckernel_engine.so")
            out = Path(tmp) / role
            env = dict(os.environ, LD_LIBRARY_PATH=f"{engine.parent}:{bundle}")
            env.pop("LD_PRELOAD", None)
            profile = args.candidate_profile if role == "candidate" else "bundle"
            subprocess.run([sys.executable, __file__, str(bundle), str(engine), str(engine),
                            "--candidate-profile", profile,
                            "--child", "--prompt", str(args.prompt), "--decode", str(args.decode),
                            "--repeats", str(args.repeats), "--output", str(out)], env=env, check=True)
            report[role] = dict(engine=fingerprint(engine), profile=profile, **json.loads(out.read_text()))
    result = compare(report["baseline"], report["candidate"], args.prompt, args.decode, args.max_regression)
    report.update(result)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
