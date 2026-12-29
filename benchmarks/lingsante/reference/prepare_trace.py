"""Offline preparation by live routing. Re-run run.py separately for candidate evidence."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from banks import publish, tag
from fp8_reference import Checkpoint, restore
from pack_experts import FORMATS, encode, quantizer
from stream import Decoder, ByteBPE, load


class Builder(Decoder):
    def __init__(self, args, pool):
        super().__init__(args.bundle, args.capture, Checkpoint())
        self.pool = pool
        self.quant = quantizer(args.ggml)
        self.root = args.banks
        self.fmt = self.stages["expert"].weights["gate_proj.weight"]["dtype"].lower()
        if self.fmt == "i8":
            self.fmt = "fp8"
        (self.root / self.fmt).mkdir(parents=True, exist_ok=True)
        for file in ("config.json", "tokenizer.json"):
            (self.root / file).write_bytes(Path(file).read_bytes())

    def bind(self, stage, chunks, prefix, key):
        dest = self.root / self.fmt if stage.name.startswith("expert") else self.root
        path = dest / (key + ".bin")
        if path.exists():
            mem = load(stage.folder / "layout.json")["memory"]
            with path.open("rb", buffering=0) as f:
                if path.stat().st_size != len(stage.buf) or f.read(32) != tag(mem, key):
                    raise ValueError(path)
                for w in stage.weights.values():
                    at = w["abs_offset"]
                    f.seek(at)
                    if (
                        f.readinto(memoryview(stage.buf)[at : at + w["size"]])
                        != w["size"]
                    ):
                        raise ValueError(path)
            return
        if any(w["dtype"].lower() in FORMATS for w in stage.weights.values()):
            data = self.cp.load(chunks)
            weights = restore(data, prefix)
            for name, w in stage.weights.items():
                at = w["abs_offset"]
                if w["dtype"].lower() in FORMATS:
                    payload = encode(
                        self.quant,
                        self.pool,
                        weights[name.removesuffix(".weight")].contiguous(),
                        w,
                    )
                else:
                    tensor = data[prefix + name]
                    if (
                        tensor.dtype
                        != {"BF16": torch.bfloat16, "F32": torch.float32}[w["dtype"]]
                    ):
                        raise ValueError(name)
                    payload = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
                memoryview(stage.buf)[at : at + w["size"]] = payload
        else:
            stage.bind(chunks, prefix)
        publish(dest, key, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "banks", "ggml", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fetch-missing", action="store_true")
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    os.environ["LING_OFFLINE"] = "0" if args.fetch_missing else "1"
    torch.set_num_threads(1)
    with ThreadPoolExecutor(args.threads) as pool:
        decoder = Builder(args, pool)
        tokens = (
            ByteBPE(load(Path("tokenizer.json")), gpt2=True).encode(args.prompt).ids
        )
        end = len(tokens) + args.steps - 1
        if not tokens or args.steps < 1 or end > decoder.capacity:
            parser.error("invalid prompt or request length")
        args.output.mkdir(parents=True, exist_ok=True)
        for t in range(end):
            token = tokens[t]
            predicted, scores = decoder.step(token)
            emb = decoder.stages["embedding"]
            (args.banks / f"token-{token}.bin").write_bytes(
                emb.buf[emb.row : emb.row + 8192]
            )
            (args.output / f"{t}.f32").write_bytes(scores)
            if t + 1 == len(tokens):
                tokens.append(predicted)
            print(json.dumps(dict(step=t, token=token, next_id=predicted)), flush=True)


if __name__ == "__main__":
    main()
