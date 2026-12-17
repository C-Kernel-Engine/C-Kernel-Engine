"""Gate deterministic fixed-token workloads against the same native target at depth zero."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time


def sweep(bundle, prompt, contexts, depths, count, threads, trials, serial=False, *, packet_only=False, profile_ops=False):
    if (profile_ops and not packet_only) or (packet_only and serial):
        raise ValueError("operation timing requires packet-only replay")
    if (not contexts or not depths or min(contexts) < 2 or max(contexts) > len(prompt)
            or min(depths) < 1 or max(depths) > count or min(count, threads, trials) <= 0
            or len(set(depths)) != len(depths) or len(set(contexts)) != len(contexts)):
        raise ValueError("invalid sweep bounds")
    manifest = (bundle/"SHA256SUMS").read_bytes()
    if [line.split()[1] for line in manifest.decode().splitlines()] != ["decode", "target.bin", "draft.bin"]:
        raise ValueError("incomplete pair manifest")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=bundle, check=True)
    identity = hashlib.sha256(manifest).hexdigest()
    for length in contexts:
        expected = None
        transactions = {}
        modes = [(False, 0), (True, 0)] + [(True, d) for d in depths]
        if packet_only:
            modes = modes[1:]
        if serial:
            modes.extend((False, d) for d in depths)
        for trial in range(trials):
            shift = trial % len(modes)
            for batch, depth in modes[shift:] + modes[:shift]:
                args = ["./decode", "--profile-ops" if profile_ops else "--profile"] + (["--batch"] if batch else [])
                args.extend(map(str, [depth, count, *prompt[:length]]))
                start = time.perf_counter_ns()
                result = json.loads(subprocess.check_output(
                    args, cwd=bundle, env={"CK_NUM_THREADS": str(threads)}))
                elapsed = time.perf_counter_ns() - start
                metrics = result.pop("profile")
                tokens = result["tokens"]
                stats = [result[key] for key in ("proposed", "accepted", "corrections", "bonuses")]
                proposed, accepted, corrections, bonuses = stats
                if expected is None:
                    expected = tokens
                if len(tokens) != count or tokens != expected:
                    raise ValueError(f"token divergence at length={length}, depth={depth}: {expected} vs {tokens}")
                if (any(type(v) is not int or v < 0 for v in stats)
                        or (not depth and any(stats))
                        or (depth and (not proposed or accepted+corrections+bonuses != count
                                       or proposed < accepted+corrections))
                        or transactions.setdefault(depth, stats) != stats):
                    raise ValueError(f"inconsistent transaction at length={length}, depth={depth}: {stats}")
                if (metrics["target_rows"] < count or not 1 <= metrics["target_calls"] <= count
                        or (not batch and metrics["target_calls"] != count)
                        or metrics["draft_rows"] < proposed or (not depth and metrics["draft_rows"])
                        or metrics["target_ns"] <= 0 or metrics["prefix_ns"] <= 0):
                    raise ValueError(f"inconsistent profile: {metrics}")
                yield dict(manifest=identity, machine=platform.machine(), threads=threads,
                           prompt=prompt[:length], trial=trial, batch=batch, depth=depth, count=count,
                           wall_ns=elapsed, **metrics, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--prompt", type=int, nargs="+", required=True, help="raw token IDs, longest prefix")
    parser.add_argument("--contexts", type=int, nargs="+", required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 3, 7])
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--serial", action="store_true", help="also run all serial assisted depths")
    for record in sweep(**vars(parser.parse_args())):
        print(json.dumps(record), flush=True)
