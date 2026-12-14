"""Compare greedy decoding and prompt lookup on the same compiled CKE target."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
from pathlib import Path
import re
import statistics
import sys
import time

from run_long_context_certification_v8 import ROOT, atomic_json, engineering_output_coherence, svg_quality

sys.path.insert(0, str(ROOT / "scripts"))
import ck_chat

CASES = ROOT / "version/v8/test_assets/practical_speculation.json"


def render(case, extra_context=""):
    spec = json.loads(CASES.read_text())
    sections = {}
    for section in (ROOT / "README.md").read_text().split("\n## ")[1:]:
        sections[section.splitlines()[0]] = section
    docs = [sections[name] for name in spec["sections"]]
    if extra_context:
        split = extra_context.find("\n", len(extra_context) // 2)
        split = split if split >= 0 else len(extra_context) // 2
        docs[2] += "\n" + extra_context[:split]
        docs[3] = extra_context[split:] + "\n" + docs[3]
    first, middle, last = spec["notes"]
    task = spec[case]
    request = task["instruction"]
    if case == "svg":
        request += " Label the stages Checkpoint, Compiler, Generated C and CPU."
    text = "\n\n".join(
        [
            "Review these project documents and release notes.",
            first,
            *docs[:3],
            middle,
            *docs[3:],
            last,
            request,
        ]
    )
    return text, task


def quality(case, task, text):
    if case == "svg":
        return svg_quality(text, task)
    checks = {
        "length": 40 <= len(text.split()) <= 100,
        "layers": bool(
            re.search(r"\b(?:32\s+(?:decoder\s+)?layers?|decoder layer count (?:of |is )?32)\b", text, re.I)
        ),
        "tensors": bool(re.search(r"\b426\s+(?:target\s+)?tensors?\b", text, re.I)),
        "deferred": bool(re.search(r"\b(defer\w*|postpon\w*|on hold|delay\w*|blocked)\b", text, re.I)),
        "rollback": "rollback" in text.lower(),
        "coherence": engineering_output_coherence(text)["pass"],
    }
    return {"pass": all(checks.values()), "checks": checks}


def compare(rows, minimum):
    ref = rows[0]
    parity = all(
        all(row[k] == ref[k] for k in ("prompt_ids", "token_ids", "stop_reason", "text")) for row in rows
    )
    complete = all(
        row["prefill_tokens"] == len(row["prompt_ids"]) >= minimum
        and row["token_ids"]
        and str(row["stop_reason"]).startswith(("eos token ", "text marker "))
        for row in rows
    )
    by_mode = {mode: [r for r in rows if r["mode"] == mode] for mode in ("ordinary", "lookup")}
    valid = (
        complete
        and parity
        and all(r["quality"]["pass"] for r in rows)
        and len(by_mode["ordinary"]) == len(by_mode["lookup"]) >= 3
        and all(r["drafted"] > 0 for r in by_mode["lookup"])
        and all(r["seconds"] > 0 for r in rows)
        and all(r["repetition"] >= 0 for r in rows)
    )
    times = {k: statistics.median(r["seconds"] for r in v) for k, v in by_mode.items() if v}
    return dict(
        stop=ref["stop_reason"],
        pairs=len(by_mode["ordinary"]),
        parity=parity,
        complete=bool(complete),
        quality=ref["quality"],
        median_seconds=times,
        prompt_tokens=len(ref["prompt_ids"]),
        generated_tokens=len(ref["token_ids"]),
        accepted=sum(r["accepted"] for r in by_mode["lookup"]),
        attempted=sum(r["drafted"] for r in by_mode["lookup"]),
        qualified=bool(valid),
        mtp_certified=False,
        wall_ratio=times["ordinary"] / times["lookup"] if valid else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--min-prompt-tokens", type=int, default=2048)
    parser.add_argument("--extra-context", type=Path, help="Insert a longer document around the middle note")
    args = parser.parse_args()
    extra = args.extra_context.read_text() if args.extra_context else ""
    if args.repeats < 1 or args.min_prompt_tokens < 2048:
        parser.error("require positive repetitions and at least 2048 input tokens")
    args.output.mkdir(parents=True, exist_ok=False)
    model = ck_chat.CKModel(str(args.model.resolve()))
    if not model.load() or not model.has_kv_decode:
        raise RuntimeError("requires a compiled target with KV decode")
    model.thinking_mode = "suppressed"
    report = dict(
        model=str(args.model.resolve()),
        threads=os.environ.get("CK_NUM_THREADS"),
        cpu=platform.machine(),
        context=model.context_window,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        verifier="sequential",
        proposer="prompt_lookup",
        cases={},
        requested_pairs=args.repeats,
        min_prompt_tokens=args.min_prompt_tokens,
    )
    try:
        for case in ("summary", "svg"):
            text, task = render(case, extra)
            prompt = model.format_chat_prompt(text)
            ids = model.encode(prompt)
            budget = task["max_tokens"]
            if len(ids) < args.min_prompt_tokens or len(ids) + budget >= model.context_window:
                raise ValueError(f"{case}: prompt={len(ids)} budget={budget} context={model.context_window}")
            (args.output / f"{case}.prompt.txt").write_text(prompt)
            print(case, len(ids), "tokens", flush=True)
            rows = []
            for rep in range(-1, args.repeats):
                pair = []
                modes = ("ordinary", "lookup")
                for mode in (modes[::-1] if rep % 2 else modes):
                    trace = dict(mode=mode, repetition=rep)
                    spec = ck_chat.SpeculativeConfig(None) if mode == "lookup" else None
                    with contextlib.redirect_stdout(io.StringIO()):
                        start = time.perf_counter()
                        answer = ck_chat.generate(
                            model,
                            prompt,
                            max_tokens=budget,
                            temperature=0,
                            repeat_penalty=1,
                            show_stats=False,
                            speculative=spec,
                            trace=trace,
                            stop_on_text=model.default_stop_text_markers(),
                        )
                        trace["seconds"] = time.perf_counter() - start
                    if trace["prompt_ids"] != ids or trace.get("prefill_tokens") != len(ids):
                        raise RuntimeError("prompt tokens not fully consumed")
                    trace.update(text=answer, quality=quality(case, task, answer))
                    atomic_json(args.output / f"{case}.{rep}.{mode}.json", trace)
                    print(rep, mode, trace["seconds"], trace["stop_reason"], flush=True)
                    pair.append(trace)
                check = compare(pair, args.min_prompt_tokens)
                if not (check["complete"] and check["parity"] and check["quality"]["pass"]):
                    rows.extend(pair)
                    break
                if rep >= 0:
                    rows.extend(pair)
            report["cases"][case] = compare(rows, args.min_prompt_tokens)
            report["cases"][case]["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
            atomic_json(args.output / "report.json", report)
    finally:
        model.free()
    return 0 if all(c["qualified"] for c in report["cases"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
