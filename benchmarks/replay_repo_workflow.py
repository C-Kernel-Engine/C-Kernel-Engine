"""Replay CKE repository review, tool results and compaction through /v1/responses."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fit(count, source, target):
    """Retokenize each candidate. BPE lengths need not be monotone."""
    header = "Review the following CKE CPU implementation.\n"
    task = "\nExplain its memory traffic, numerical reductions and bottlenecks. Draw an SVG data flow diagram.\n"
    lo, hi = 0, len(source)
    best, size = "", 0
    while lo <= hi:
        mid = (lo + hi) // 2
        text = header + source[:mid] + task
        n = count(text)
        if n <= target:
            if n > size:
                best, size = text, n
            lo = mid + 1
        else:
            hi = mid - 1
    if size < target - 8 or not best:
        raise ValueError(f"insufficient source or tokenizer boundary for {target} tokens (got {size})")
    return best


def measure(client, stage, owner, prompt, budget, count, capacity):
    n = count(prompt)
    if n + budget > capacity:
        raise ValueError(f"{stage} needs {n} prompt + {budget} output tokens, capacity {capacity}")
    start = time.perf_counter_ns()
    response = client.post("/v1/responses", json=dict(
        model="probe", input=prompt, temperature=0, user=owner, max_output_tokens=budget))
    elapsed = (time.perf_counter_ns() - start) / 1e6
    response.raise_for_status()
    body = response.json()
    perf = body["performance"]
    state = perf["prefix_cache"]
    usage = body["usage"]
    answer = body["output_text"]
    if (usage["input_tokens"] != n or state["reused_tokens"] + state["suffix_tokens"] != n
            or state["request_id"] != body["id"]):
        raise RuntimeError("raw token or request accounting mismatch")
    return dict(stage=stage, prompt_sha256=digest(prompt), output_sha256=digest(answer),
                input_tokens=n, output_tokens=usage["output_tokens"], wall_ms=elapsed,
                prefill_ms=perf["prefill_ms"], decode_ms=perf["decode_ms"], state=state), answer


def workflow(client, count, source, target, budget, capacity, emit):
    prompt = fit(count, source, target)
    tool = (ROOT / "include/ck_threadpool.h").read_text()[:2048]
    turns = []
    for stage in ("scan", "tool", "compact"):
        row, answer = measure(client, stage, "resident", prompt, budget, count, capacity)
        emit(dict(mode="resident", **row))
        turns.append((prompt, row))
        if stage == "scan":
            prompt += answer + "\nTool result from include/ck_threadpool.h:\n" + tool
            prompt += "\nWrite a C test that verifies worker synchronization.\n"
        elif stage == "tool":
            prompt = ("Compacted review of CKE quantized CPU inference. Prior analysis excerpt:\n"
                      + turns[0][0][-512:] + "\nProposed test excerpt:\n" + answer[:1024]
                      + "\nIdentify any missing coverage.\n")
    # Replay the exact inputs, including resident output, even if cold generation differs.
    for prompt, warm in turns:
        row, _ = measure(client, warm["stage"], "cold-" + warm["stage"],
                         prompt, budget, count, capacity)
        if row["state"]["reused_tokens"] or row["prompt_sha256"] != warm["prompt_sha256"]:
            raise RuntimeError("cold control was not independent")
        emit(dict(mode="cold", same_output=row["output_sha256"] == warm["output_sha256"], **row))


def summarize(rows):
    """Keep timing results, but withhold speed ratios for unequal generations."""
    stages = ("scan", "tool", "compact")
    phases = ("resident", "cold")
    if [(r["mode"], r["stage"]) for r in rows] != [(m, s) for m in phases for s in stages]:
        raise ValueError("expected complete resident and cold traces")
    if len({r["state"]["request_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate request")
    scan, tool = (r["state"] for r in rows[:2])
    if tool["reused_tokens"] and (tool["previous_request_id"] != scan["request_id"]
                                   or tool["reused_tokens"] != scan["committed_tokens"]):
        raise ValueError("reuse does not match the previous committed boundary")
    result = {}
    for mode in phases:
        batch = [r for r in rows if r["mode"] == mode]
        result[mode] = {k: sum(r[k] for r in batch) for k in
                        ("input_tokens", "output_tokens", "wall_ms", "prefill_ms", "decode_ms")}
        for k in ("reused_tokens", "suffix_tokens", "decode_prompt_rows"):
            result[mode][k] = sum(r["state"][k] for r in batch)
    if result["cold"]["reused_tokens"] or rows[2]["state"]["reused_tokens"]:
        raise ValueError("unexpected history in control or compacted request")
    if any(w["prompt_sha256"] != c["prompt_sha256"] for w, c in zip(rows[:3], rows[3:])):
        raise ValueError("unmatched prompts")
    equal = all(w["output_sha256"] == c["output_sha256"] and w["output_tokens"] == c["output_tokens"]
                for w, c in zip(rows[:3], rows[3:]))
    result["equal_outputs"] = equal
    result["speedup"] = result["cold"]["wall_ms"] / result["resident"]["wall_ms"] if equal else None
    return result


def main():
    from fastapi.testclient import TestClient
    from server.live import create_app
    from server.session_v8 import SessionV8, CK_SESSION_REQUEST_RAW_PROMPT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--prompt", type=int, default=10000)
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    capacity = json.loads((args.bundle / "layout_decode.json").read_text())["config"]["context_length"]
    if min(args.prompt, args.output_tokens, args.threads) < 1 or args.prompt + args.output_tokens > capacity:
        parser.error("invalid workload or insufficient compiled capacity")
    source = "".join(f"\nFile: {p.name}\n" + p.read_text() for p in
                     (ROOT / "src/kernels" / name for name in
                      ("gemm_kernels_q6k_q8k.c", "gemm_kernels_q4k_q8k_vnni.c", "attention_kernels.c")))
    session = SessionV8.open(args.bundle.resolve(), context_length=capacity, num_threads=args.threads)
    try:
        app = create_app(session, model="probe", context_length=capacity, chat_template="",
                         allow_untemplated=True, flags=CK_SESSION_REQUEST_RAW_PROMPT, resident_prefix=True)
        with TestClient(app) as client, args.out.open("x") as out:
            rows = []

            def emit(row):
                rows.append(row)
                print(json.dumps(dict(target=args.prompt, budget=args.output_tokens,
                                      capacity=capacity, threads=args.threads, **row)), file=out, flush=True)
            workflow(client, session.count_tokens, source, args.prompt,
                     args.output_tokens, capacity, emit)
            print(json.dumps(summarize(rows), indent=2))
    finally:
        session.close()


if __name__ == "__main__":
    main()
