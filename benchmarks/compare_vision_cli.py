"""Compare fresh CPU CLI processes on the fixed Qwen3-VL store-number fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
from statistics import median
import subprocess
import sys
import time

if __package__:
    from .bench_v8_qwen3vl_ocr import ASSET_DIR, CK_RUN_V8, _extract_report_path
else:
    from bench_v8_qwen3vl_ocr import ASSET_DIR, CK_RUN_V8, _extract_report_path

QUESTION = "What is the store number? Reply with just the number."


def commands(args):
    workers = str(args.workers)
    common = ["-m", str(args.model), "--mmproj", str(args.mmproj), "--image", str(args.png)]
    options = ["-c", "1024", "-t", workers, "-tb", workers, "--temp", "0",
               "--image-min-tokens", "128", "-n", "32", "-ngl", "0", "--no-mmproj-offload"]
    return {
        "cke": [sys.executable, str(CK_RUN_V8), "run", str(args.model), "--mmproj", str(args.mmproj),
                "--image-path", str(ASSET_DIR / "v8_ocr_receipt.ppm"), "--image-min-tokens", "128",
                "--prompt", QUESTION, "--chat-template", "qwen3vl", "--context-len", "1024",
                "--thinking-mode", "suppressed", "--max-tokens", "32", "--temperature", "0",
                "--gemm-schedule", "auto"],
        "llama": [str(args.llama), *common, "-p", QUESTION, *options],
        "ik": [str(args.ik), *common, "-p", "<__media__>" + QUESTION, *options],
        # Let bash handle the Cosmopolitan APE loader on hosts without binfmt.
        "llamafile": ["bash", "-c", 'exec "$@"', "ape", str(args.llamafile.resolve()), "--gpu", "disable", "--cli", *common, "-p", QUESTION, *options],
    }


def check(name, stdout, stderr):
    answer = stdout.strip()
    extra = {}
    if name == "ik":
        # The pinned mtmd fork writes the response and timing footer to stderr.
        match = re.search(r"warmup: flash attention is (?:enabled|disabled)\s+(.*?)\s+llama_print_timings:", stderr, re.S)
        answer = match.group(1).strip() if match else None
    if name == "cke":
        path = _extract_report_path(stdout + "\n" + stderr)
        if path is None:
            raise ValueError("missing CKE bridge report")
        report = json.loads(path.read_text())
        answer = report["generated_text"].strip()
        extra = {key: report[key] for key in ("prompt_tokens", "generated_token_ids",
                                               "top_logits", "generation_stop_reason", "timings")}
    if answer != "17":
        raise ValueError(f"{name} did not return the expected answer")
    return extra


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "mmproj", "png", "llama", "ik", "llamafile", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1 or args.workers != len(os.sched_getaffinity(0)) or args.rounds < 1:
        parser.error("use taskset to pin exactly --workers CPUs and request positive rounds")
    from PIL import Image
    ppm = ASSET_DIR / "v8_ocr_receipt.ppm"
    with Image.open(ppm) as source, Image.open(args.png) as target:
        if source.size != target.size or source.convert("RGB").tobytes() != target.convert("RGB").tobytes():
            parser.error("PNG pixels differ from the receipt")
    cmds = commands(args)
    hashes = {str(p): digest(p) for p in (ppm, args.model, args.mmproj, args.png,
                                           args.llama, args.ik, args.llamafile, CK_RUN_V8)}
    env = dict(os.environ, CK_NUM_THREADS=str(args.workers), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    rows = []
    names = list(cmds)
    reference = None
    for i in range(args.rounds + 1):
        for name in names:
            cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
            start = time.perf_counter()
            result = subprocess.run(cmds[name], env=env, capture_output=True, text=True, check=True)
            wall = time.perf_counter() - start
            end = resource.getrusage(resource.RUSAGE_CHILDREN)
            cores = (end.ru_utime + end.ru_stime - cpu.ru_utime - cpu.ru_stime) / wall
            details = check(name, result.stdout, result.stderr)
            if name == "cke":
                signature = {k: v for k, v in details.items() if k != "timings"}
                if reference is not None and signature != reference:
                    raise ValueError("CKE token or logit drift")
                reference = signature
            rows.append(dict(engine=name, round=i, seconds=wall, cores=cores, **details))
        names = names[1:] + names[:1]
    medians = {name: median(r["seconds"] for r in rows if r["engine"] == name and r["round"])
               for name in names}
    args.out.write_text(json.dumps(dict(commands=cmds, sha256=hashes, affinity=sorted(os.sched_getaffinity(0)),
                                        samples=rows, median_seconds=medians), indent=2, allow_nan=False)+"\n")
    if __package__:
        from . import runtime_ledger as ledger
    else:
        import runtime_ledger as ledger
    labels = {"llama": "llama.cpp", "ik": "ik_llama.cpp"}
    samples = {labels.get(name, name): [row["seconds"] for row in rows
               if row["engine"] == name and row["round"]] for name in names}
    key = ledger.save("qwen3-vl", "receipt_cli", ledger.host(), samples,
                      dict(sha256=hashes, samples=rows, answer="17",
                           runner=ledger.fingerprint(__file__)), verified=True)
    print(f"SQLite trial {key}")
    print(medians)


if __name__ == "__main__":
    main()
