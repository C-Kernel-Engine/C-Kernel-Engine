"""Replay greedy ZAYA single-forward blocks on CPU from released BF16 weights."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from scripts.zaya_checkpoint import packed_cpu_profile
from tests.replay_zaya_decoder_reference import decoder_geometry, load_weights
from tests.test_v8_zaya_single_forward import compile_mtp, compile_step
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder


def checkpoint_revision(path, supplied):
    if supplied:
        return supplied, "argument"
    if path.parent.name == "snapshots":
        return path.name, "snapshot_path"
    return None, "unknown"


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--packed", action="store_true", help="use packed reference arithmetic on AVX512 BF16 or AVX2/FMA")
    parser.add_argument(
        "--capture-drafts", action="store_true", help="save inputs for offline draft precision sweeps"
    )
    parser.add_argument("--draft-dtype", choices=("BF16", "Q4_K", "Q5_K", "Q6_K", "Q8_0"), default="BF16")
    parser.add_argument("--ggml", type=Path, help="libggml-base for offline reference packing")
    parser.add_argument("--checkpoint-revision", help="Source commit for a local checkpoint copy")
    args = parser.parse_args()
    if args.draft_dtype != "BF16" and args.ggml is None:
        parser.error("packed draft conversion requires --ggml")
    config = json.loads((args.checkpoint / "config.json").read_text())
    if args.passes < 1 or config["single_forward"] != dict(
        block_size=16, draft_head_type="dspark_markov", markov_rank=256, mask_token_id=4
    ):
        parser.error("expected ZAYA1.5 single-forward config and a positive pass count")
    torch.set_num_threads(4)
    geometry = decoder_geometry(config)
    geometry.update(packed=args.packed, reference_arithmetic=args.packed)
    with np.load(args.reference, allow_pickle=False) as fixture:
        prompt = fixture["prompt_ids"][0].tolist()
        expected = fixture["expected_ids"].tolist()
        reference = fixture["logits"].copy()
    if (
        not prompt
        or not expected
        or reference.shape != (len(expected), geometry["vocab"])
        or not np.isfinite(reference).all()
        or reference.argmax(axis=1).tolist() != expected
    ):
        raise ValueError("invalid token or logit reference")
    build_start = perf_counter()
    _, _, schema = build_decoder(len(prompt), **geometry)
    weights = load_weights(args.checkpoint, schema)
    heads = load_file(args.checkpoint / "draft-heads.safetensors")
    projection = heads["diffusion_output_layer.weight"]
    if args.draft_dtype == "BF16":
        weights["diffusion_output_layer.weight"] = projection.view(torch.uint16).numpy()
    else:
        from tests.replay_zaya_draft_precision import pack_reference

        weights["diffusion_output_layer.weight"], projection = pack_reference(
            args.ggml, projection, args.draft_dtype
        )
        geometry["draft_dtype"] = args.draft_dtype
    w1 = heads["diffusion_markov_head.w1"]
    w2 = heads["diffusion_markov_head.w2"].T.contiguous()
    if w1.shape != (geometry["vocab"], 256) or w2.shape != w1.shape:
        raise ValueError("invalid rank-256 Markov head")
    mtp = compile_mtp(args.output / "mtp", torch, w1, w2)
    setup_seconds = perf_counter() - build_start
    drafts = [4] * 7
    history = None
    reports = []
    offset = 0
    stop = "pass_limit"
    failure = None
    eos = config.get("eos_token_id")
    for step in range(args.passes):
        pass_start = perf_counter()
        print("Compiling block", step, flush=True)
        forward, retain = compile_step(
            args.output / str(step), torch, len(prompt), geometry, weights, file_backed=True, history=history
        )
        start = perf_counter()
        trace = {}
        target, canvas, hidden, _ = forward(prompt, drafts, trace=trace)
        after_forward = perf_counter()
        committed, proposals, scores = mtp(target, canvas, drafts if step else [])
        after_mtp = perf_counter()
        chain_seed = committed
        if eos in committed:
            committed = committed[: committed.index(eos) + 1]
        history = retain(committed)
        after_retain = perf_counter()
        seconds = after_retain - start
        del forward, retain
        if args.capture_drafts:
            np.savez(
                args.output / str(step) / "draft_inputs.npz",
                hidden=hidden.view(torch.uint16).numpy(),
                target=target.view(torch.uint16).numpy(),
                drafts=np.asarray(drafts if step else [], dtype=np.int32),
                proposals=np.asarray(proposals, dtype=np.int32),
                committed=np.asarray(chain_seed, dtype=np.int32),
            )
        oracle_start = perf_counter()
        n = min(len(committed), len(expected) - offset)
        delta = target[:n].float().numpy() - reference[offset : offset + n]
        # Match the ordered provider's accumulation and FP32 -> BF16 cast.
        # Chunk along vocabulary to keep the FP64 oracle bounded.
        oracle = torch.cat(
            [(hidden.double() @ shard.double().T).float() for shard in projection.split(8192)], dim=1
        )
        if args.draft_dtype != "BF16":
            torch.testing.assert_close(trace["wide"], oracle, atol=2e-4, rtol=2e-5)
            if not torch.equal(canvas, trace["wide"].bfloat16()):
                raise ValueError("incorrect packed draft BF16 narrowing")
        oracle = oracle.bfloat16()
        prev = [chain_seed[-1], *proposals[:-1]]
        base = canvas[len(chain_seed) : len(chain_seed) + 7]
        conditioned = torch.addmm(base.double(), w1[prev].double(), w2.double().T).float().bfloat16()
        over = int(np.count_nonzero(np.abs(delta) > 0.02 + 0.02 * np.abs(reference[offset : offset + n])))
        if not (
            torch.isfinite(target).all()
            and torch.isfinite(canvas).all()
            and torch.isfinite(oracle).all()
            and torch.isfinite(conditioned).all()
        ):
            raise ValueError("nonfinite block")
        head_matches = torch.equal(scores.argmax(1), conditioned.argmax(1))
        if n < len(committed):
            failure = "reference_exhausted"
        elif committed != expected[offset : offset + n]:
            failure = "token_mismatch"
        elif over:
            failure = "logit_mismatch"
        elif (
            not head_matches
            or (args.draft_dtype == "BF16" and not torch.equal(canvas, oracle))
            or not torch.equal(scores, conditioned)
        ):
            failure = "draft_mismatch"
        # The verifier may have accepted tokens past EOS. Count only consumed
        # tokens and never attribute the bootstrap token to the draft model.
        accepted = min(len(chain_seed) - 1, len(committed)) if step else 0
        extra = int(bool(step) and len(committed) > accepted)
        after_oracle = perf_counter()
        report = dict(
            parity_status="fail" if failure else "pass",
            failure=failure,
            generated_tokens=len(committed),
            unchecked_tokens=len(committed) - n,
            attempted_drafts=len(drafts) if step else 0,
            accepted_drafts=accepted,
            correction_tokens=extra if accepted < len(drafts) else 0,
            bonus_tokens=extra if accepted == len(drafts) else 0,
            bootstrap_tokens=int(step == 0),
            build_seconds=start - pass_start,
            forward_seconds=after_forward - start,
            proposal_verification_seconds=after_mtp - after_forward,
            state_retention_seconds=after_retain - after_mtp,
            oracle_seconds=after_oracle - oracle_start,
            total_seconds=after_oracle - pass_start,
            draft_dtype=args.draft_dtype,
            over_bound=over,
            markov_ids_match=head_matches,
            step=step,
            drafts=drafts if step else [],
            committed=committed,
            next_drafts=proposals,
            seconds=seconds,
            compared_tokens=n,
            reference_ids=expected[offset : offset + n],
            target_max_abs=float(np.abs(delta).max()) if n else None,
            draft_max_abs=float((canvas.float() - oracle.float()).abs().max()),
            markov_max_abs=float((scores.float() - conditioned.float()).abs().max()),
        )
        print(json.dumps(report), flush=True)
        (args.output / str(step) / "result.json").write_text(json.dumps(report, indent=2))
        reports.append(report)
        if failure:
            stop = failure
            print(
                f"{failure} at pass {step}, offset {offset}: compared {n} of {len(committed)} "
                f"emitted tokens against {len(expected)} reference rows",
                file=sys.stderr,
            )
            break
        if eos in committed:
            stop = "eos"
            break
        offset += len(committed)
        prompt = [committed[-1]]
        drafts = proposals

    revision, provenance = checkpoint_revision(args.checkpoint, args.checkpoint_revision)
    totals = {
        key: sum(r[key] for r in reports)
        for key in (
            "generated_tokens",
            "compared_tokens",
            "unchecked_tokens",
            "attempted_drafts",
            "accepted_drafts",
            "correction_tokens",
            "bonus_tokens",
            "bootstrap_tokens",
            "forward_seconds",
            "proposal_verification_seconds",
            "state_retention_seconds",
            "oracle_seconds",
            "build_seconds",
            "over_bound",
        )
    }
    totals["build_seconds"] += setup_seconds
    summary = dict(
        **totals,
        draft_dtype=args.draft_dtype,
        passes=len(reports),
        requested_passes=args.passes,
        reference_rows=len(expected),
        stop_reason=stop,
        parity_status="fail" if failure else "pass",
        cpu_profile=packed_cpu_profile() if args.packed else "portable_experimental",
        machine=platform.machine(),
        ck_num_threads=os.getenv("CK_NUM_THREADS", "auto"),
        checkpoint_revision=revision,
        revision_source=provenance,
        setup_seconds=setup_seconds,
        total_seconds=perf_counter() - started,
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return int(failure is not None)


if __name__ == "__main__":
    raise SystemExit(main())
