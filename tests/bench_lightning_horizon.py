"""Measure actual filled CKE prompts, sharing prefill and verifying both greedy continuations."""

import argparse
import hashlib
import html
import json
import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from tests.bench_lightning_decode import continue_decode
from tests.lightning_decode import Decoder
from tests.lightning_tasks import ROOT, TASKS, chat, grade
from version.v8.scripts.speculative_policy_v8 import AcceptancePolicy
from version.v8.scripts.strict_json_v8 import load_unique_json


def write_json(path, item):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, indent=2) + "\n")
    tmp.replace(path)


def report(folder):
    """Publish only completed samples. Never execute generated markup in the report."""
    rows = []
    for path in sorted(folder.glob("[0-9]*-*.json"), key=lambda p: int(p.name.split("-")[0])):
        r = load_unique_json(path)
        passed = "Pass" if r["check_passed"] else "Review"
        answer = html.escape(r["answer"])
        extra = r.get("adaptive")
        policy = (
            "—"
            if not extra
            else (
                f"{extra['seconds']:.2f}s / {extra['decode_speedup']:.2f}× / "
                f"{extra['accepted']}/{extra['proposed']} / {extra['cutoff_after'] or 'never'}"
            )
        )
        rows.append(f"""<tr><td>{r["budget"]:,}<td>{r["prompt_tokens"]:,}
<td><details><summary>{html.escape(r["task"])}</summary><pre>{answer}</pre></details>
<td>{len(r["output_ids"])}<td>{r["accepted"]}/{r["proposed"]}
<td>{r["ordinary_seconds"]:.2f}<td>{r["mtp_seconds"]:.2f}
<td>{r["decode_speedup"]:.2f}×<td>{policy}<td>{passed}</tr>""")
    tmp = folder / "report.tmp"
    tmp.write_text(
        """<!doctype html><meta charset="utf-8"><title>Lightning CPU task results</title>
<style>body{font:16px system-ui;margin:3vw;color:#19324a}table{border-collapse:collapse}
th,td{padding:.65rem;border-bottom:1px solid #ccd6df;text-align:left;vertical-align:top}
th{background:#e8f1f6}pre{max-width:32rem;white-space:pre-wrap;overflow-wrap:anywhere}
summary{cursor:pointer;color:#076c63}</style>
<h1>Lightning CPU task results</h1>
<p>Each completed pair produced identical greedy tokens. Select a task to review the answer.
Times in seconds exclude the shared prompt. Speedup above 1× favors MTP.
The final column reports the task check. A structural pass still needs human review.</p>
<table><thead><tr><th>Budget<th>Prompt<th>Task<th>Output tokens<th>Accepted<th>Ordinary<th>MTP<th>Speedup<th>Adaptive time / speedup / hits / cutoff<th>Check</tr></thead>
<tbody>"""
        + "".join(rows)
        + "</tbody></table>"
    )
    tmp.replace(folder / "report.html")


def material():
    """Use tracked CKE sources in deterministic order, with guide and examples first."""
    sources = [
        "docs/QUANTIZATION_GUIDE.md",
        "docs/Q5_Q8_KERNEL_ANALYSIS.md",
        "src/kernels/gemm_kernels_q4_0.c",
        "docs/01-llm-kernel-shapes.md",
        "docs/02-kernel-parallelism-and-backends.md",
        "README.md",
    ]
    sources += sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "src/kernels").glob("*.c")
        if str(p.relative_to(ROOT)) not in sources
    )
    for name in sources:
        yield "\nFile " + name + "\n" + (ROOT / name).read_text(errors="replace") + "\n"


def state_arrays(model, tag):
    for name in model.cache_names:
        row = model.view(name)
        yield tag + name, row if name.endswith("__mamba_state") else row[:, : model.position]


def save(path, key, target, draft, last):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(
            f,
            key=key,
            position=target.position,
            last=last,
            **dict(state_arrays(target, "target_")),
            **dict(state_arrays(draft, "draft_")),
        )
    tmp.replace(path)


def restore(path, key, target, draft):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["key"]) != key:
            raise ValueError("prefix checkpoint identity mismatch")
        n = int(data["position"])
        if not 0 < n <= target.capacity:
            raise ValueError("invalid saved position")
        target.position = n
        draft.position = n - 1
        for name, array in (*state_arrays(target, "target_"), *state_arrays(draft, "draft_")):
            val = data[name]
            if val.shape != array.shape or val.dtype != array.dtype or not np.isfinite(val).all():
                raise ValueError(f"invalid checkpoint array {name}")
            array[:] = val
        last = data["last"]
        if last.shape != (target.width,) or last.dtype != np.float32 or not np.isfinite(last).all():
            raise ValueError("invalid saved hidden state")
        return last


def advance(target, draft, ids, last, callback=None):
    """Keep draft one row behind. Each new input completes its previous hidden/token pair."""
    for token in ids:
        if last is not None:
            draft.sync(token, last)
        anchor, last = target.step(token)
        if callback:
            callback(last)
    return anchor, last


def compare(
    target,
    draft,
    anchor,
    hidden,
    tokenizer,
    task,
    limit,
    stops,
    reverse,
    filled,
    policy=None,
):
    closing_tool = tokenizer.token_to_id("</tool_call>")
    modes = [("ordinary", None), ("mtp", draft)]
    if policy is not None:
        modes.append(("adaptive", draft))
    reports = {}
    for mode, head in reversed(modes) if reverse else modes:
        with target.transaction(), draft.transaction():
            reports[mode] = continue_decode(
                target,
                head,
                anchor,
                hidden,
                limit,
                -1,
                policy=policy if mode == "adaptive" else None,
                stop=lambda token: token in stops or token == closing_tool,
            )
    ordinary, mtp = reports["ordinary"], reports["mtp"]
    if ordinary["tokens"] != mtp["tokens"]:
        raise RuntimeError("ordinary and MTP outputs differ")
    tokens = ordinary["tokens"]
    stopped = tokens[-1] in stops or tokens[-1] == closing_tool
    answer = tokenizer.decode(tokens[:-1] if tokens[-1] in stops else tokens, skip_special_tokens=False)
    verdict = grade(task, answer, stopped=stopped, filled=filled)
    pairs = mtp["decisions"]
    result = {
        "answer": answer,
        "output_ids": tokens,
        "stopped": stopped,
        "check_passed": verdict == "passed",
        "check_stage": verdict,
        "ordinary_seconds": ordinary["decode_seconds"],
        "mtp_seconds": mtp["decode_seconds"],
        "decode_speedup": ordinary["decode_seconds"] / mtp["decode_seconds"],
        "accepted": sum(a == b for a, b in pairs),
        "proposed": len(pairs),
        "proposal_and_truth": pairs,
        "ordinary_first": not reverse,
    }
    if policy is not None:
        trial = reports["adaptive"]
        attempted = trial["decisions"]
        if trial["tokens"] != tokens or attempted != pairs[: len(attempted)]:
            raise RuntimeError("adaptive replay diverged from fixed MTP")
        result["adaptive"] = {
            "seconds": trial["decode_seconds"],
            "decode_speedup": ordinary["decode_seconds"] / trial["decode_seconds"],
            "accepted": sum(a == b for a, b in attempted),
            "proposed": len(attempted),
            "cutoff_after": trial["cutoff_after"],
        }
    return result


def run(args, root, folder, c, tokenizer, target, draft):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    stops = {c["eos_token_id"], tokenizer.token_to_id("<|im_end|>")}
    # Split the rendered prompt once. The growing repository history is an
    # explicit token stream, so tokenization boundaries stay fixed on resume.
    marker = "__CKE_SOURCE_EXCERPTS__"

    def parts(task):
        before, after = chat(root, task, marker, offer_tool="tool" in args.tasks, filled=args.fill).split(
            marker
        )
        return encode(before), encode(after)

    prefix, _ = parts(args.tasks[0])
    suffix = {task: parts(task)[1] for task in args.tasks}
    reserve = args.tokens + max(map(len, suffix.values()))
    wanted = max(args.budgets) - reserve if args.fill else args.source_tokens + len(prefix)
    if wanted <= len(prefix) or wanted + reserve > max(args.budgets):
        raise ValueError("insufficient budget")
    source, segments = [], []
    for piece in material():
        ids = encode(piece)
        segments.append(dict(offset=len(prefix) + len(source), tokens=len(ids),
                             text_sha256=hashlib.sha256(piece.encode()).hexdigest(),
                             ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()))
        source.extend(ids)
        if len(prefix) + len(source) >= wanted:
            break
    history = (prefix + source)[:wanted]
    if len(history) != wanted:
        raise ValueError("source corpus too short")
    identity = hashlib.sha256(b"lightning-native-bpe-grade-v2")
    for name in ["config.json", "model.safetensors.index.json", "chat_template.jinja", "tokenizer.json"]:
        identity.update((root / name).read_bytes())
    # Prevent resuming with replaced weights even when the index did not change.
    for shard in sorted(root.glob("*.safetensors")):
        info = shard.stat()
        identity.update(f"{shard.name}:{info.st_size}:{info.st_mtime_ns}".encode())
    identity.update(np.asarray(history, dtype="<i4").tobytes())
    identity.update(json.dumps([args.tasks, args.tokens, args.budgets, suffix], sort_keys=True).encode())
    policy = None
    if args.adaptive:
        identity.update(b"checked-acceptance-6-of-8-v1")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            policy = AcceptancePolicy(Path(tmp), 8, 6)
    key = identity.hexdigest()
    checkpoint = folder / "prefix.npz"
    last = restore(checkpoint, key, target, draft)
    for budget in args.budgets:
        n = budget - reserve if args.fill else wanted
        if n <= len(prefix) or n + reserve > budget:
            raise ValueError("invalid context allocation")
        if target.position > n:
            continue
        started = perf_counter()
        begin = target.position

        def progress(row, n=n, begin=begin, started=started):
            pos = target.position
            if pos % 128 == 0:
                print(
                    "prefill",
                    pos,
                    "of",
                    n,
                    round((pos - begin) / (perf_counter() - started), 3),
                    "tokens/s",
                    flush=True,
                )
            if pos % 2048 == 0:
                save(checkpoint, key, target, draft, row)

        if begin < n:
            _, last = advance(target, draft, history[begin:n], last, progress)
            save(checkpoint, key, target, draft, last)
        for j, task in enumerate(args.tasks):
            path = folder / f"{budget}-{task}.json"
            if path.exists():
                if load_unique_json(path)["key"] != key:
                    raise ValueError("stale result")
                continue
            print("testing", budget, task, "prefix", n, flush=True)
            before, after = parts(task)
            if before != prefix:
                raise ValueError("all tasks must use the same tool schema")
            anchor, row = advance(target, draft, after, last)
            prompt_length = target.position
            if prompt_length + args.tokens > budget:
                raise ValueError("prompt exceeds budget")
            result = compare(
                target,
                draft,
                anchor,
                row,
                tokenizer,
                task,
                args.tokens,
                stops,
                j % 2 == 1,
                args.fill,
                policy,
            )
            result.update(
                key=key,
                task=task,
                budget=budget,
                prompt_tokens=prompt_length,
                prompt_sha256=hashlib.sha256(np.asarray(history[:n] + after, dtype="<i4").tobytes()).hexdigest(),
                source_segments=[s for s in segments if s["offset"] < n],
                prefix_tokens=len(prefix), suffix_tokens=len(after),
                max_new_tokens=args.tokens,
                threads=os.environ.get("CK_NUM_THREADS"),
            )
            write_json(path, result)
            report(folder)
            print(json.dumps(result), flush=True)
            last = restore(checkpoint, key, target, draft)


def main():
    from version.v8.scripts.true_bpe_v8 import nemotron_tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--budgets", type=int, nargs="+", default=[32768])
    parser.add_argument("--source-tokens", type=int, default=160)
    parser.add_argument("--fill", action="store_true")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Also time one-way fallback to ordinary decode after fewer than six hits in eight proposals",
    )
    args = parser.parse_args()
    if args.budgets != sorted(set(args.budgets)) or args.tokens < 3 or min(args.budgets) <= args.tokens:
        parser.error("use increasing budgets and allow at least three output tokens")
    if not args.fill and len(args.budgets) != 1:
        parser.error("use --fill to sweep multiple budgets")
    root = args.checkpoint
    c = load_unique_json(root / "config.json")
    tokenizer = nemotron_tokenizer(root / "tokenizer.json")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        capacity = max(args.budgets)
        target = Decoder(Path(tmp) / "target", c, capacity, checkpoint=root, verifier=True)
        draft = Decoder(Path(tmp) / "draft", c, capacity, checkpoint=root, draft=True)
        run(args, root, args.output, c, tokenizer, target, draft)


if __name__ == "__main__":
    main()
