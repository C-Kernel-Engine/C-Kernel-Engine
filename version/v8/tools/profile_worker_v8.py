"""Opt-in target-side benchmark for a trusted Linux v8 phase-batch text bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from threading import Barrier
import time
from urllib.request import Request, build_opener, ProxyHandler

from open_ir_visualizer_v8 import generate_html_report
from performance_planner_v8 import serving_window


def measure(url, payload, barrier):
    client = build_opener(ProxyHandler({}))
    request = Request(url + "/v1/responses", payload, {"Content-Type": "application/json"})
    barrier.wait(timeout=10)
    start = time.monotonic()
    first = last = result = None
    events = 0
    with client.open(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event["type"] == "response.output_text.delta":
                last = time.monotonic()
                first = first or last
                events += 1
            elif event["type"] in ("response.completed", "response.incomplete"):
                result = event["response"]
    if not result or events < 2 or result["performance"]["stop_reason"] not in ("token_limit", "eos"):
        raise ValueError("incomplete stream or too few output tokens")
    return dict(start=start, end=time.monotonic(), first=first, last=last, events=events,
                usage=result["usage"], performance=result["performance"])


def profile(args):
    root = args.bundle.resolve()
    host = root / "ck-host-v8"
    manifest = root / "weights_manifest.map"
    layout = json.loads((root / "layout_decode.json").read_text())
    config = json.loads((root / "config.json").read_text())
    dtypes = sorted({line.split("|")[1] for line in manifest.read_text().splitlines()
                     if line and not line.startswith("#")})
    digest = {}
    for path in (host, root / "libmodel.so", root / "libckernel_engine.so",
                 root / "libckernel_tokenizer.so", manifest, root / "weights.bump",
                 root / "layout_decode.json", root / "config.json"):
        with path.open("rb") as source:
            h = hashlib.sha256()
            for block in iter(lambda: source.read(1048576), b""):
                h.update(block)
            digest[path.name] = h.hexdigest()
    prompt = args.prompt_file.read_text() if args.prompt_file else "Count from 1 to 500, one number per line."
    payload = json.dumps(dict(model="local", input=prompt, max_output_tokens=args.tokens,
                              temperature=0, stream=True)).encode()
    affinity = sorted(os.sched_getaffinity(0))
    if not 1 <= args.threads <= len(affinity) or args.runs < 1 or not 2 <= args.tokens <= 8192:
        raise ValueError("check affinity, threads, runs and output token limit")
    env = dict(CK_NUM_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
               CK_NATIVE_BATCH2="phase", CK_NATIVE_STATE_BYTES=str(args.state_budget),
               LD_LIBRARY_PATH=str(root), PATH="/nonexistent")
    url = f"http://127.0.0.1:{args.port}"
    rows = []
    with subprocess.Popen([host, "--server", root, "--port", str(args.port)], env=env) as worker:
        try:
            client = build_opener(ProxyHandler({}))
            for _ in range(600):
                if worker.poll() is not None:
                    raise RuntimeError("worker exited before readiness")
                try:
                    with client.open(url + "/v1/cke/batch-observation", timeout=2) as response:
                        if json.load(response)["server_instance_id"] != f"native_{worker.pid}":
                            raise RuntimeError("another worker owns the chosen endpoint")
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError("worker did not start")
            with ThreadPoolExecutor(2) as pool:
                for count in [2] + [1, 2] * args.runs:
                    barrier = Barrier(count)
                    streams = list(pool.map(lambda _: measure(url, payload, barrier), range(count)))
                    rows.append(dict(streams=streams, **serving_window(streams)))
            status = Path(f"/proc/{worker.pid}/status").read_text().splitlines()
            peak = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmHWM:"))
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name") and ":" in line), platform.machine())
    return dict(schema="cke.worker_profile.v1", measured_at=datetime.now(timezone.utc).isoformat(),
                cpu=cpu, isa=platform.machine(), affinity=affinity, threads=args.threads,
                model=config.get("model_name", root.name), dtypes=dtypes, sha256=digest,
                context=layout["config"]["context_length"], state_budget=args.state_budget,
                decode_arena=layout["memory"]["arena"]["total_size"], peak_rss=peak,
                sequence_buffers={b["name"]: b["size"] for b in layout["memory"]["activations"]["buffers"]
                                  if b.get("lifetime") == "sequence"},
                request_sha256=hashlib.sha256(payload).hexdigest(), output_limit=args.tokens,
                schedule="phase", warmup=rows[0], runs=rows[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New report path outside the verified bundle")
    parser.add_argument("--port", type=int, default=18472)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--state-budget", type=int, required=True, help="Extra batch state budget in bytes")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--prompt-file", type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    if (not target.parent.is_dir() or target.suffix != ".html" or target.exists() or target.with_suffix(".json").exists()
            or args.bundle.resolve() in target.parents or not 1 <= args.port <= 65535):
        parser.error("supply a free port and new .html and .json paths outside the bundle")
    report = profile(args)
    target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    generate_html_report(args.bundle.resolve(), output_path=target, worker_profile=report)
