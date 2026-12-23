"""Compare greedy generated Lightning decode and one-step MTP on the same CPU target."""

import argparse
import hashlib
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


def check_row(actual, reference, *, name, position):
    """Reject drift anywhere in a row, even if the winning token is unchanged."""
    actual = np.asarray(actual)
    reference = np.asarray(reference)
    if actual.shape != reference.shape or actual.ndim != 1 or not actual.size:
        raise ValueError(f"{name} shape mismatch at row {position}")
    error = np.abs(actual - reference)
    failed = ~np.isfinite(error) | (error > 2e-4 + 1e-4 * np.abs(reference))
    if failed.any():
        col = int(np.flatnonzero(failed)[0])
        raise ValueError(
            f"{name} differs at row {position}, column {col}: "
            f"generated={actual[col]}, reference={reference[col]}, max_abs={error.max()}"
        )
    return float(error.max())


def check_target(model, ids, hidden, logits, *, residuals=None, trace=None):
    """Teacher-force the ordinary circuit and retain its actual inputs to the draft."""
    if not ids or len(ids) != len(hidden) or len(ids) != len(logits):
        raise ValueError("expected one reference row per target token")
    if residuals and trace is None:
        raise ValueError("residual comparison requires a trace")
    states = []
    error = hidden_error = 0.0
    model.reset()
    for i, token in enumerate(ids):
        actual, h = model.step(token)
        if residuals is not None:
            for key, rows in residuals.items():
                observed = model.view(key)[0]
                if rows.shape != (len(ids), *observed.shape):
                    raise ValueError(f"residual shape mismatch for {key}")
                if not np.isfinite(observed).all() or not np.isfinite(rows[i]).all():
                    raise ValueError(f"nonfinite {key} at row {i}")
                diff = float(np.abs(observed - rows[i]).max())
                trace[key] = max(trace.get(key, 0.0), diff)
        if actual != int(logits[i].argmax()):
            raise ValueError(f"target argmax differs from Transformers at row {i}")
        error = max(error, check_row(model.view("draft_logits")[0], logits[i], name="target logits", position=i))
        hidden_error = max(hidden_error, check_row(h, hidden[i], name="target hidden", position=i))
        states.append(h.copy())
    return {"matched": len(ids), "max_abs_logits": error, "max_abs_hidden": hidden_error}, np.stack(states)


def check_pairs(model, ids, hidden, logits):
    """Compare both computed rows, including discarded candidates, to the same forced prefix."""
    model.reset()
    checked = accepted = rejected = 0
    maxima = {"logits": 0.0, "hidden": 0.0}
    while model.position + 1 < len(ids):
        i = model.position
        truth, _, bonus = model.verify_pair(ids[i], ids[i + 1])
        if truth != int(logits[i].argmax()) or (bonus is not None) != (truth == ids[i + 1]):
            raise ValueError(f"verifier decision differs at row {i}")
        if bonus is not None:
            if bonus[0] != int(logits[i + 1].argmax()):
                raise ValueError(f"verifier bonus differs at row {i + 1}")
            accepted += 1
        else:
            rejected += 1
        if model.position != i + 1 + int(bonus is not None):
            raise ValueError(f"verifier committed wrong number of tokens at row {i}")
        for key, expected in (("hidden", hidden), ("logits", logits)):
            actual = model._pair[2]("draft_" + key)
            for j in range(2):
                error = check_row(actual[j], expected[i + j], name="pair " + key, position=i + j)
                maxima[key] = max(maxima[key], error)
        checked += 2
    return {"rows": checked, "accepted": accepted, "rejected": rejected, "max_abs": maxima}


def check_draft(draft, ids, states, expected):
    """Check every cached position against a fresh independent causal prefix."""
    if not ids or len(ids) != len(states):
        raise ValueError("expected one target state per draft token")
    draft.reset()
    maxima = {}
    for i, token in enumerate(ids):
        proposal, _ = draft.step(token, states[i])
        for key, rows in expected.items():
            if key == "indices":
                if not np.array_equal(draft.view(key, np.int32)[0], rows[i]):
                    raise ValueError(f"draft expert selection differs at row {i}")
                continue
            error = check_row(draft.view(key)[0], rows[i], name=key, position=i)
            maxima[key] = max(maxima.get(key, 0.0), error)
        if proposal != int(expected["draft_logits"][i].argmax()):
            raise ValueError(f"draft argmax differs at row {i}")
    return {"matched": len(ids), "max_abs": maxima}


def oracle_check(model, root, ids, *, draft=None, draft_weights=None, trace=None):
    """Compare the target to Transformers and the conditioned draft to PyTorch."""
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHConfig

    from tests.capture_lightning_mtp import capture, checkpoint_reader

    config = NemotronHConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = "eager"
    residuals = {}

    def observe(layer, kind, rows):
        suffix = "attn_residual" if kind == "full_attention" else "out"
        residuals[f"l{layer}__{suffix}"] = rows.numpy().copy()

    hidden, logits = capture(config, checkpoint_reader(root), ids, observe=observe if trace is not None else None)
    result, states = check_target(model, ids, hidden.numpy(), logits.numpy(),
                                  residuals=residuals, trace=trace)
    result["pairs"] = check_pairs(model, ids, hidden.numpy(), logits.numpy())
    if draft is not None:
        import torch
        from tests.replay_lightning_mtp import reference

        shifted = ids[1:] + [int(logits[-1].argmax())]
        expected = reference(load_unique_json(root / "config.json"), draft_weights, shifted, torch.from_numpy(states))
        result["draft"] = check_draft(draft, shifted, states, {k: v.numpy() for k, v in expected.items()})
    return result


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


def checkpoint_plan(root, config, capacity):
    """Count generated weight storage before opening tensors or compiling C."""
    from math import prod
    from version.v8.scripts.lightning_mtp_v8 import build_mtp, build_target

    def weight_bytes(schema):
        return sum(prod(shape) * {"BF16": 2, "F32": 4}[dtype] for shape, dtype in schema.values())

    index = load_unique_json(root / "model.safetensors.index.json")["weight_map"]
    shards = set(index.values())
    if not shards or any(not isinstance(s, str) or Path(s).name != s or
                         not s.endswith(".safetensors") for s in shards):
        raise ValueError("missing or invalid Lightning shard names")
    for shard in sorted(shards):
        if not (root / shard).is_file() or (root / shard).stat().st_size == 0:
            raise ValueError(f"missing or empty Lightning shard {shard}")
    target = weight_bytes(build_target(config, capacity)[2])
    draft = weight_bytes(build_mtp(config, 1, capacity=capacity)[2])
    # Pair verification shares target weights. The draft has a separate arena.
    return {
        "shards": len(shards),
        "checkpoint_file_bytes": sum((root / s).stat().st_size for s in shards),
        "target_weight_bytes": target, "draft_weight_bytes": draft,
        "combined_weight_bytes": target + draft,
        "scope": "Declared weight payload only. Excludes caches, activations, alignment, compiler and loader memory.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokens", default=8, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--plan-only", action="store_true", help="check shard presence and estimate weight bytes without loading tensors")
    parser.add_argument("--inputs-only", action="store_true", help="verify exact prompt IDs without loading weights")
    args = parser.parse_args()
    if args.tokens < 3 or args.repeats < 1:
        parser.error("two-row verification requires at least three output tokens and one trial")
    if args.plan_only and (args.inputs_only or args.oracle):
        parser.error("--plan-only cannot run the oracle or inputs-only mode")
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
        "index_sha256": hashlib.sha256((root / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "oracle_status": "pending" if args.oracle else "not_requested",
        "tokens": args.tokens,
        "repeats": args.repeats,
        "threads": os.getenv("CK_NUM_THREADS"),
        "results": {},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    plan = checkpoint_plan(root, c, capacity)
    plan.update(index_sha256=report["index_sha256"], capacity=capacity)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(plan), flush=True)
    if args.plan_only:
        return
    started = perf_counter()
    print("Compiling target and verifier", flush=True)
    target = Decoder(args.output / "target", c, capacity, checkpoint=root, verifier=True)
    print(f"Target ready after {perf_counter()-started:.1f}s. Compiling draft", flush=True)
    draft = Decoder(args.output / "draft", c, capacity, checkpoint=root, draft=True)
    report["startup_seconds"] = perf_counter() - started
    for key, ids in prompts.items():
        print("Measuring", key, ids, flush=True)
        result = measure(target, draft, ids, args, c["eos_token_id"])
        report["results"][key] = result
        print(json.dumps(result), flush=True)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.oracle:
        from tests.lightning_decode import load_weights
        from version.v8.scripts.lightning_mtp_v8 import build_mtp

        draft_weights = load_weights(root, build_mtp(c, 1)[2])
        failures = []
        for key, result in report["results"].items():
            rows = result["prompt_ids"] + result["output_ids"][:-1]
            result["residual_max_abs"] = {}
            try:
                result["oracle"] = oracle_check(target, root, rows, draft=draft, draft_weights=draft_weights,
                                                trace=result["residual_max_abs"])
            except ValueError as error:
                failures.append(key)
                result["oracle"] = {"error": str(error)}
            print(key, result["oracle"], flush=True)
            (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

        report["oracle_status"] = "failed" if failures else "passed"
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        if failures:
            raise ValueError(f"oracle mismatch for {failures}, see {args.output / 'results.json'}")


if __name__ == "__main__":
    main()
