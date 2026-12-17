"""Greedy live target oracle. Rebuild the complete prefix after every rejection."""

import argparse
import json
from pathlib import Path

import numpy as np

from tests.capture_qwen_mtp_teacher import digest
from tests.mtp_training_fixture import DraftHead
from tests.train_qwen_mtp_pilot import load, verify


def generate(prompt, limit, eos, target, draft, commit):
    """Stateless full-prefix target. Only verified IDs enter the public history."""
    history = list(prompt)
    accepted = attempted = 0
    pending = None
    while len(history) - len(prompt) < limit:
        h, scores = pending if pending is not None else target(history)
        anchor = int(scores[-1].argmax())
        history.append(anchor)
        if anchor == eos or len(history) - len(prompt) == limit:
            break
        candidate = draft(h[-1], anchor)
        # Score the proposed pair in private. On a miss even recurrent state
        # from this invocation is discarded. The next call uses committed IDs.
        pair_hidden, pair = target([*history, candidate])
        ok, token = commit(pair[-2], candidate)
        pending = (pair_hidden, pair) if ok else None
        attempted += 1
        accepted += ok
        history.append(token)
        if token == eos:
            break
    return history[len(prompt) :], accepted, attempted


def main():
    import torch
    from safetensors.torch import load_file

    from tests.replay_qwen35_nextn_block import load_target

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "companion", "teacher", "pilot", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    meta, table, requests = load(args.teacher)
    report = json.loads((args.pilot / "report.json").read_text())
    if (
        report["teacher_sha256"] != digest(args.teacher / "manifest.json")
        or report["artifact_sha256"] != digest(args.pilot / "head.npz")
        or digest(args.companion) != meta["draft_sha256"]
    ):
        raise ValueError("draft identity mismatch")
    for filename, value in meta["hashes"].items():
        if (
            Path(filename).name != filename
            or digest(args.checkpoint / filename) != value
        ):
            raise ValueError("teacher checkpoint changed")
    with np.load(args.pilot / "head.npz") as artifact:
        head = DraftHead(
            args.out, 1, table, dict(artifact), Path("build/libckernel_engine.so")
        )
    with torch.inference_mode():
        config = json.loads((args.checkpoint / "config.json").read_text())[
            "text_config"
        ]
        model = load_target(args.checkpoint, config, load_file(args.companion))

        def target(history):
            hidden = model(
                input_ids=torch.tensor([history]), use_cache=False
            ).last_hidden_state[0, -2:]
            return hidden.float().numpy(), (
                hidden @ model.embed_tokens.weight.T
            ).float().numpy()

        def draft(h, anchor):
            return int(head.predict(h[None], np.array([anchor], np.int32)).argmax())

        results = []
        for r, a, _ in requests:
            if r["split"] != "test":
                continue
            prompt = a["ids"][: r["prompt_len"]].tolist()
            tokens, hits, trials = generate(
                prompt,
                len(a["replay"]),
                meta["eos"],
                target,
                draft,
                lambda scores, token: verify(head.lib, scores, token),
            )
            if tokens != a["replay"].tolist():
                raise ValueError(f"live greedy mismatch {r['group']}")
            item = {
                "group": r["group"],
                "tokens": tokens,
                "hits": hits,
                "attempts": trials,
            }
            results.append(item)
            print(item, flush=True)
        (args.out / "live.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
