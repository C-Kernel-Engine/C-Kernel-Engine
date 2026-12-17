"""Offline BF16 teacher oracle for a one-extra-token CKE draft. Raw text only."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PINNED_HASHES = {
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
PROMPTS = [
    ("train", "code", "Write a Python function to reverse a list.\n\n```python\n"),
    (
        "train",
        "docs",
        "Document this function in plain English. int add(int a, int b) { return a + b; }\n",
    ),
    ("train", "json", "Return a JSON object for an apple priced at 3 dollars.\n{"),
    ("validation", "arithmetic", "What is 13 plus 29? Explain your calculation.\n"),
    ("test", "cache", "Explain how a CPU cache saves time when scanning an array.\n"),
    (
        "test",
        "tool",
        "Write JSON for a weather tool call with city London and units metric.\n{",
    ),
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def agreement(cached, replay):
    if len(cached) != len(replay):
        raise ValueError("inconsistent teacher replay length")
    for index, (a, b) in enumerate(zip(cached, replay, strict=True)):
        if a != b:
            return index
    return len(cached)


def main():
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    from tests.replay_qwen35_nextn_block import load_target

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "companion", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=7)
    parser.add_argument(
        "--domains", action="store_true", help="use fixed domain transfer splits"
    )
    parser.add_argument(
        "--diagnose-prefix",
        action="store_true",
        help="report and stop before the first disputed held-out ID",
    )
    args = parser.parse_args()
    if args.diagnose_prefix and not args.domains:
        parser.error("prefix diagnostics require --domains")
    prompts = PROMPTS
    if args.domains:
        from tests.mtp_domain_prompts import PROMPTS as prompts
    if not 2 <= args.tokens <= 64:
        parser.error("use 2 to 64 tokens")
    folder = args.checkpoint
    config = json.loads((folder / "config.json").read_text())["text_config"]
    if config.get("tie_word_embeddings") is not True or config["hidden_size"] != 2560:
        raise ValueError("expected tied Qwen3.5-4B")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    args.out.mkdir(parents=True)
    paths = [
        folder / name
        for name in ("config.json", "tokenizer.json", "model.safetensors.index.json")
    ]
    paths.extend(sorted(folder.glob("*.safetensors")))
    meta = {
        "model": "Qwen/Qwen3.5-4B",
        "reference_revision": REVISION,
        "hashes": {p.name: digest(p) for p in paths},
        "draft_sha256": digest(args.companion),
        "template": "raw",
        "tap": "last_hidden_state",
        "precision": "BF16",
        "eos": config["eos_token_id"],
        "requests": [],
    }
    if meta["hashes"] != PINNED_HASHES:
        raise ValueError("checkpoint differs from pinned Qwen3.5-4B")
    with torch.inference_mode():
        target = load_target(folder, config, load_file(args.companion))
        table = target.embed_tokens.weight
        if table.dtype != torch.bfloat16:
            raise ValueError("expected BF16")
        np.save(args.out / "table.npy", table.view(torch.uint16).numpy())
        meta["table_sha256"] = digest(args.out / "table.npy")
        for split, group, prompt in prompts:
            ids = tokenizer.encode(prompt).ids
            start = len(ids)
            times = []
            cache = None
            states = []
            for i in range(args.tokens):
                before = perf_counter()
                result = target(
                    input_ids=torch.tensor([ids if i == 0 else ids[-1:]]),
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = result.past_key_values
                h = result.last_hidden_state[0, -1]
                token = int((h @ table.T).argmax())
                times.append(perf_counter() - before)
                states.append(h.float().numpy())
                ids.append(token)
                if token == meta["eos"]:
                    break
            # Independent full-prefix execution checks the greedy shift.
            full = target(
                input_ids=torch.tensor([ids[:-1]]), use_cache=False
            ).last_hidden_state[0]
            replay = (full[start - 1 :] @ table.T).argmax(-1).tolist()
            dispute = None
            if args.diagnose_prefix and split == "test" and replay != ids[start:]:
                matched = agreement(ids[start:], replay)
                dispute = {"index": matched, "cached": ids[start:], "full": replay}
                print("teacher divergence", group, dispute, flush=True)
                ids = ids[: start + matched]
                replay = replay[:matched]
                states = states[:matched]
                times = times[:matched]
            if replay != ids[start:] or len(states) < 2:
                raise ValueError(
                    f"teacher replay disagrees for {group}: {replay} vs {ids[start:]}"
                )
            path = args.out / (group + ".npz")
            np.savez(
                path,
                ids=np.array(ids, np.int32),
                hidden=np.stack(states),
                replay=np.array(replay, np.int32),
                prefix=full[: start - 1].float().numpy(),
            )
            row = {
                "split": split,
                "group": group,
                "prompt": prompt,
                "prompt_len": start,
                "sha256": digest(path),
                "prefill_s": times[0],
                "decode_s": times[1:],
            }
            if dispute is not None:
                row["divergence"] = dispute
            meta["requests"].append(row)
            print(group, ids[start:], flush=True)
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
