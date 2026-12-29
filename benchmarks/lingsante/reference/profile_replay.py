"""Capture non-overlapping wall-time regions and actual cache storage on an offline step."""

import ctypes
import functools
import json
import os
import resource
import time
from pathlib import Path

import torch
import fp8_reference as run


def main():
    os.environ["LING_OFFLINE"] = "1"
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    cp = run.Checkpoint()
    lib = ctypes.CDLL("./providers.so")
    cfg = json.loads(Path("config.json").read_text())
    states = [{} for _ in range(72)]
    rows = [
        json.loads(s)
        for s in Path("fp8.log").read_text().splitlines()
        if s.startswith("{")
    ]
    tokens = rows[0]["tokens"]
    expected = torch.from_file("fp8-0.f32", size=157184)
    times = []
    cache = []
    layer = -1
    depth = 0

    def record(name, elapsed):
        times.append(
            dict(
                op=name, layer=layer if layer < len(states) else -1, time_us=elapsed / 1000, mode="decode", token_id=0
            )
        )

    def timed(fn, name):
        @functools.wraps(fn)
        def call(*args, **kw):
            nonlocal layer, depth
            if depth:
                return fn(*args, **kw)
            depth += 1
            if name == "restore FP8/BF16" and layer == -1:
                layer = 0
            start = time.perf_counter_ns()
            result = fn(*args, **kw)
            record(name, time.perf_counter_ns() - start)
            depth -= 1
            return result

        return call

    for fn, label in [
        ("embed", "embedding_forward_bf16_fp32 + cached row staging"),
        ("norm", "rmsnorm"),
        ("kda", "KDA attention"),
        ("mla", "MLA attention"),
        ("route", "router + reference check"),
        ("ffn", "MLP SwiGLU"),
        ("restore", "restore FP8/BF16"),
    ]:
        setattr(run, fn, timed(getattr(run, fn), label))

    def layer_end(info):
        nonlocal layer
        i = info["layer"]
        if rows[i + 1]["ids"] != info["ids"]:
            raise ValueError(f"route mismatch at layer {i}")
        for name, state in states[i].items():
            cache.append(
                dict(
                    name=f"layer.{i}.cache.{name}",
                    size=state.untyped_storage().nbytes(),
                    shape=list(state.shape),
                    dtype="fp32",
                    usage="MLA KV" if i % 8 == 7 else "KDA state",
                )
            )
        layer = i + 1
        print(i, flush=True)

    start = time.perf_counter_ns()
    logits = run.step(cp, lib, cfg, states, tokens, run.dense, layer_end)
    duration = time.perf_counter_ns() - start
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
    record(
        "Other incl. file reads, head and orchestration",
        duration - sum(round(e["time_us"] * 1000) for e in times),
    )
    stats = dict(
        entries=times,
        cache=cache,
        wall_ns=duration,
        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        matched_logits=logits.numel(),
        matched_routes=sum(len(r["ids"][0]) for r in rows[1:-1] if r["ids"]),
    )
    Path("replay_profile.json").write_text(json.dumps(stats))
    print(duration, stats["matched_logits"], stats["matched_routes"])


if __name__ == "__main__":
    main()
