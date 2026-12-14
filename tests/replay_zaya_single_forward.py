"""Replay greedy ZAYA single-forward blocks on CPU from released BF16 weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from tests.replay_zaya_decoder_reference import decoder_geometry, load_weights
from tests.test_v8_zaya_single_forward import compile_mtp, compile_step
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--packed", action="store_true", help="use AVX512-BF16 reference arithmetic")
    parser.add_argument(
        "--capture-drafts", action="store_true", help="save inputs for offline draft precision sweeps"
    )
    parser.add_argument("--draft-dtype", choices=("BF16", "Q4_K", "Q5_K", "Q6_K", "Q8_0"), default="BF16")
    parser.add_argument("--ggml", type=Path, help="libggml-base for offline reference packing")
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
    failed = False
    drafts = [4] * 7
    history = None
    generated = []
    on_reference = True
    for step in range(args.passes):
        print("Compiling block", step, flush=True)
        forward, retain = compile_step(
            args.output / str(step), torch, len(prompt), geometry, weights, file_backed=True, history=history
        )
        start = perf_counter()
        trace = {}
        target, canvas, hidden, _ = forward(prompt, drafts, trace=trace)
        committed, proposals, scores = mtp(target, canvas, drafts if step else [])
        if args.capture_drafts:
            np.savez(
                args.output / str(step) / "draft_inputs.npz",
                hidden=hidden.view(torch.uint16).numpy(),
                target=target.view(torch.uint16).numpy(),
                drafts=np.asarray(drafts if step else [], dtype=np.int32),
                proposals=np.asarray(proposals, dtype=np.int32),
                committed=np.asarray(committed, dtype=np.int32),
            )
        chain_seed = committed
        if config.get("eos_token_id") in committed:
            committed = committed[: committed.index(config["eos_token_id"]) + 1]
        history = retain(committed)
        seconds = perf_counter() - start
        del forward, retain
        offset = len(generated)
        generated.extend(committed)
        prompt = [committed[-1]]
        n = max(0, min(len(committed), len(expected) - offset)) if on_reference else 0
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
        on_reference &= committed[:n] == expected[offset : offset + n]
        failed |= bool(
            over
            or not on_reference
            or not head_matches
            or (args.draft_dtype == "BF16" and not torch.equal(canvas, oracle))
            or not torch.equal(scores, conditioned)
        )
        report = dict(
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
        drafts = proposals
        if config.get("eos_token_id") in committed:
            break
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
