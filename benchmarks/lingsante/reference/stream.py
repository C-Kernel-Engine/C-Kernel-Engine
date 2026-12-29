"""Streaming of pinned checkpoint bytes into generated CKE stages.

Run with python -I -S. The host binds bytes, follows selected expert IDs and
commits proposed state only after every generated call in a step succeeds.
"""

import argparse
import json
import os
from pathlib import Path
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import Stage, load
from ranges import Checkpoint, fetch
from true_bpe_v8 import ByteBPE


class Decoder:
    def __init__(self, root, capture=False, checkpoint=None):
        self.cp = checkpoint if checkpoint is not None else Checkpoint()
        self.cfg = load(Path("config.json"))
        names = "embedding kda mla dense router shared shared_clamped expert expert_clamped skip_sum head"
        self.stages = {key: Stage(root / key, capture) for key in names.split()}
        self.state = {}
        self.position = 0
        self.capacity = len(self.stages["mla"].view("cache")) // (64 * 320 * 4)

    def bind(self, stage, chunks, prefix, key):
        stage.bind(chunks, prefix)

    def step(self, token):
        if (
            type(token) is not int
            or not 0 <= token < 157184
            or self.position >= self.capacity
        ):
            raise ValueError((token, self.position, self.capacity))
        cp, s = self.cp, self.stages
        [(file, start, _, _)] = cp.groups["model.word_embeddings.weight"]
        base = token * 8192
        emb = s["embedding"]
        emb.row = emb.weights["model.word_embeddings.weight"]["abs_offset"] + base
        emb.buf[emb.row : emb.row + 8192] = fetch(
            file, start + base, start + base + 8192
        ).read_bytes()
        x = emb(token=struct.pack("<i", token)).view("hidden")
        proposed = {}
        for i in range(72):
            before = time.monotonic()
            prefix = f"model.layers.{i}."
            chunks = cp.prefetch([(i, None)])
            attention = s["mla" if i % 8 == 7 else "kda"]
            self.bind(attention, chunks, prefix, f"attention-{i}")
            external = {
                key: self.state[(i, key)]
                if (i, key) in self.state
                else bytes(len(attention.view(key)))
                for key in attention.states
            }
            if attention.name == "mla":
                external["position"] = struct.pack("<i", self.position)
            attention(hidden=x, **external)
            for key, out in attention.states.items():
                proposed[i, key] = bytes(attention.view(out))
            z = attention.view("post")
            ids = ()
            if i < 4:
                f = s["dense"]
                self.bind(f, chunks, prefix + "mlp.", f"ffn-{i}")
                y = f(hidden=z).view("down")
            else:
                router = s["router"]
                self.bind(router, chunks, prefix, f"router-{i}")
                ids = struct.unpack("<8i", router(hidden=z).view("ids"))
                if len(set(ids)) != 8 or min(ids) < 0 or max(ids) >= 512:
                    raise ValueError(ids)
                requests = {j: cp.prefetch([(i, j)]) for j in sorted(ids)}
                shared = s[
                    "shared_clamped"
                    if self.cfg["share_expert_swiglu_limit_list"][i]
                    else "shared"
                ]
                self.bind(shared, chunks, prefix + "mlp.shared_experts.", f"ffn-{i}")
                y = shared(hidden=z).view("down")
                expert = s[
                    "expert_clamped"
                    if self.cfg["expert_swiglu_limit_list"][i]
                    else "expert"
                ]
                for j, req in requests.items():
                    self.bind(expert, req, prefix + f"mlp.experts.{j}.", f"{i}-{j}")
                    at = 4 * ids.index(j)
                    y = expert(
                        hidden=z, running=y, route=router.view("routes")[at : at + 4]
                    ).view("accum")
            x = s["skip_sum"](skip=attention.view("skip_sum"), branch=y).view("hidden")
            print(
                json.dumps(
                    dict(
                        step=self.position,
                        layer=i,
                        ids=ids,
                        seconds=time.monotonic() - before,
                    )
                ),
                flush=True,
            )
        head = s["head"]
        if not head.calls:
            self.bind(
                head, cp.prefetch(["model.norm.weight", "lm_head.weight"]), "", "head"
            )
        head(hidden=x)
        result = struct.unpack("<i", head.view("prediction"))[0]
        self.state = proposed
        self.position += 1
        return result, bytes(head.view("scores_out"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--token", type=int)
    source.add_argument("--prompt", default="Hello")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument(
        "--fetch-missing",
        action="store_true",
        help="allow pinned network range requests for missing weights and metadata",
    )
    args = parser.parse_args()
    os.environ["LING_OFFLINE"] = "0" if args.fetch_missing else "1"
    decoder = Decoder(args.bundle, args.capture)
    tokenizer = ByteBPE(load(Path("tokenizer.json")), gpt2=True)
    prompt = tokenizer.encode(args.prompt).ids if args.token is None else [args.token]
    if not prompt or args.steps < 1 or len(prompt) + args.steps - 1 > decoder.capacity:
        parser.error("steps outside compiled capacity")
    args.output.mkdir(parents=True, exist_ok=True)
    tokens = list(prompt)
    for step in range(len(prompt) + args.steps - 1):
        token = tokens[step]
        start = time.perf_counter()
        predicted, logits = decoder.step(token)
        (args.output / f"{step}.f32").write_bytes(logits)
        print(
            json.dumps(
                dict(
                    step=step,
                    token=token,
                    next_id=predicted,
                    seconds=time.perf_counter() - start,
                )
            ),
            flush=True,
        )
        if step >= len(prompt) - 1:
            tokens.append(predicted)
    print(json.dumps(dict(prompt=prompt, tokens=tokens, text=tokenizer.decode(tokens))))
    print(
        json.dumps({name: [v.calls, v.elapsed] for name, v in decoder.stages.items()})
    )
