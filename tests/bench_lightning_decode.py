"""Compare greedy generated Lightning decode and one-step MTP on the same CPU target."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from tests.lightning_decode import Decoder
from version.v8.scripts.strict_json_v8 import load_unique_json

PROMPTS = {
    "coding": "def add(a, b):\n    return",
    "reasoning": "2 + 2 =",
    "conversation": "Hello, how are you",
}


def generate(target, draft, ids, limit, eos, *, stop=None):
    """Batch one. Offer only authoritative tokens, in order, to the optional stop callback."""
    if not ids or type(limit) is not int or limit < 1:
        raise ValueError("nonempty prompt and positive token budget required")
    target.reset()
    if draft is not None:
        draft.reset()
    start = perf_counter()
    for i, token in enumerate(ids):
        anchor, hidden = target.step(token)
        if draft is not None and i + 1 < len(ids):
            # Draft row i pairs target hidden i with the *next* actual token.
            draft.sync(ids[i + 1], hidden)
    ready = perf_counter()
    return continue_decode(target, draft, anchor, hidden, limit, eos, stop=stop, start=start, ready=ready)


def continue_decode(
    target,
    draft,
    anchor,
    hidden,
    limit,
    eos,
    *,
    stop=None,
    start=None,
    ready=None,
    policy=None,
):
    """Resume the same greedy loop from a prefilled prompt."""
    if start is None:
        start = ready = perf_counter()
    output = []
    decisions = []
    draft_seconds = []
    cutoff_after = None

    def emit(token):
        output.append(token)
        interrupted = stop(token) if stop is not None else False
        return interrupted or token == eos or len(output) == limit

    while not emit(anchor):
        if draft is None or limit - len(output) < 2:
            anchor, hidden = target.step(anchor)
            continue
        t = perf_counter()
        proposal, _ = draft.step(anchor, hidden)
        draft_seconds.append(perf_counter() - t)
        truth, row, bonus = target.verify_pair(anchor, proposal)
        decisions.append([proposal, truth])
        if policy is not None and policy(decisions):
            # The verifier has already committed the authoritative target state.
            # We can abandon this draft, but cannot resume it after skipping KV rows.
            cutoff_after = len(decisions)
            draft = None
        if bonus is None:
            anchor, hidden = truth, row
            continue
        if emit(truth):
            break
        anchor, hidden = bonus
        # Synchronize draft KV through the accepted token if another pair is possible.
        if draft is not None and anchor != eos and limit - len(output) >= 3:
            draft.sync(truth, row)
    end = perf_counter()
    return {
        "tokens": output,
        "decisions": decisions,
        "seconds": end - start,
        "prefill_seconds": ready - start,
        "decode_seconds": end - ready,
        "draft_seconds": draft_seconds,
        "cutoff_after": cutoff_after,
    }


def oracle_check(model, root, ids):
    """Compare every ordinary target position to one teacher-forced Transformers pass."""
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHConfig

    from tests.capture_lightning_mtp import capture, checkpoint_reader

    config = NemotronHConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = "eager"
    hidden, logits = capture(config, checkpoint_reader(root), ids)
    error = 0.0
    hidden_error = 0.0
    model.reset()
    for i, token in enumerate(ids):
        actual, h = model.step(token)
        if actual != int(logits[i].argmax()):
            raise ValueError(f"target argmax differs from Transformers at row {i}")
        error = max(error, float(np.abs(model.view("draft_logits")[0] - logits[i].numpy()).max()))
        hidden_error = max(hidden_error, float(np.abs(h - hidden[i].numpy()).max()))
    return {"matched": len(ids), "max_abs_logits": error, "max_abs_hidden": hidden_error}


def measure(target, draft, ids, args, eos):
    expected = None
    trials = {"ordinary": [], "mtp": []}
    for trial in range(args.repeats + 1):
        for mode in ["ordinary", "mtp"] if trial % 2 == 0 else ["mtp", "ordinary"]:
            result = generate(target, draft if mode == "mtp" else None, ids, args.tokens, eos)
            if expected is None:
                expected = result["tokens"]
            if result["tokens"] != expected:
                raise ValueError(f"target parity failed for {mode}, trial {trial}")
            if trial:
                trials[mode].append(result)
    decisions = trials["mtp"][0]["decisions"]
    if any(run["decisions"] != decisions for run in trials["mtp"]):
        raise ValueError("nondeterministic draft")
    report = {
        "prompt_ids": ids,
        "output_ids": expected,
        "accepted": sum(a == b for a, b in decisions),
        "proposed": len(decisions),
        "proposal_and_truth": decisions,
    }
    for mode, runs in trials.items():
        seconds = median(r["seconds"] for r in runs)
        decode = median(r["decode_seconds"] for r in runs)
        report[mode] = {
            "end_to_end_seconds": seconds,
            "decode_seconds": decode,
            "decode_tok_s": (len(expected) - 1) / decode if len(expected) > 1 else None,
            "samples_seconds": [r["seconds"] for r in runs],
        }
    report["end_to_end_speedup"] = (
        report["ordinary"]["end_to_end_seconds"] / report["mtp"]["end_to_end_seconds"]
    )
    if decisions:
        report["median_proposal_seconds"] = median(t for run in trials["mtp"] for t in run["draft_seconds"])
    return report


def verified_prompts(root, config):
    from version.v8.scripts.true_bpe_v8 import nemotron_tokenizer

    tokenizer = nemotron_tokenizer(root / "tokenizer.json")
    prompts = {name: [config["bos_token_id"]] + tokenizer.encode(prompt).ids
               for name, prompt in PROMPTS.items()}
    expected = load_unique_json(Path(__file__).parent / "fixtures/lightning/prompts.json")
    if prompts != expected:
        raise ValueError("Lightning prompt IDs differ from the independent reference")
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", default=8, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--inputs-only", action="store_true", help="verify exact prompt IDs without loading weights")
    args = parser.parse_args()
    if args.tokens < 3 or args.repeats < 1:
        parser.error("two-row verification requires at least three output tokens and one trial")
    root = args.checkpoint
    c = load_unique_json(root / "config.json")
    prompts = verified_prompts(root, c)
    if args.inputs_only:
        if args.oracle:
            parser.error("--oracle requires model execution")
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "inputs.json").write_text(json.dumps(prompts, indent=2) + "\n")
        print("Verified three native prompt sequences. No generation requested.")
        return
    capacity = max(map(len, prompts.values())) + args.tokens
    report = {
        "tokens": args.tokens,
        "repeats": args.repeats,
        "threads": os.getenv("CK_NUM_THREADS"),
        "results": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    print("Compiling target and verifier", flush=True)
    target = Decoder(args.output / "target", c, capacity, checkpoint=root, verifier=True)
    print("Compiling draft", flush=True)
    draft = Decoder(args.output / "draft", c, capacity, checkpoint=root, draft=True)
    for key, ids in prompts.items():
        print("Measuring", key, ids, flush=True)
        result = measure(target, draft, ids, args, c["eos_token_id"])
        report["results"][key] = result
        print(json.dumps(result), flush=True)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.oracle:
        for key, result in report["results"].items():
            rows = result["prompt_ids"] + result["output_ids"][:-1]
            result["oracle"] = oracle_check(target, root, rows)
            print(key, result["oracle"], flush=True)
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
