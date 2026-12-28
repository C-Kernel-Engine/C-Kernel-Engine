"""Streaming of pinned checkpoint bytes into generated CKE stages.

Run with python -I -S. The host binds bytes, follows selected expert IDs and
commits proposed state only after every generated call in a step succeeds.
"""

import argparse
import ctypes as c
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from checked_bundle_evidence_v8 import load_verified_checked_bundle
from ranges import Checkpoint, fetch
from true_bpe_v8 import ByteBPE


def load(path):
    return json.loads(path.read_bytes())


class Stage:
    def __init__(self, folder, capture):
        self.name = folder.name
        meta = folder / "build-identity.json"
        digest = hashlib.sha256(meta.read_bytes()).hexdigest()
        hashes = load(meta)["identity_inputs"]
        for file, key in [
            ("layout", "layout"),
            ("call", "call_ir"),
            ("circuit", "circuit"),
        ]:
            if (
                hashlib.sha256((folder / (file + ".json")).read_bytes()).hexdigest()
                != hashes[key + "_sha256"]
            ):
                raise ValueError(f"stale {file} in {folder}")
        graph = load(folder / "circuit.json")
        self.lib = load_verified_checked_bundle(folder / "generated.so", meta, digest)
        self.fn = getattr(self.lib, graph["native_entry"]["function"])
        self.fn.argtypes = [c.c_void_p, c.c_size_t]
        self.fn.restype = c.c_int
        self.states = graph["state_transitions"]
        mem = load(folder / "layout.json")["memory"]
        self.buf = mmap.mmap(
            -1, mem["arena"]["total_size"], flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        self.ptr = c.addressof(c.c_char.from_buffer(self.buf))
        self.slots = {a["name"]: a for a in mem["activations"]["buffers"]}
        self.weights = {a["name"]: a for a in mem["weights"]["entries"]}
        self.capture = folder / "arena.bin" if capture else None
        self.calls = 0
        self.elapsed = 0

    def view(self, name):
        a = self.slots[name]
        start = a["abs_offset"]
        return memoryview(self.buf)[start : start + a["size"]]

    def bind(self, chunks, prefix):
        remaining = set(self.weights)
        for task, entries in chunks:
            bind = [
                (key[len(prefix) :], value)
                for key, value in entries.items()
                if key.startswith(prefix) and key[len(prefix) :] in remaining
            ]
            if not bind:
                continue
            with task.result().open("rb", buffering=0) as f:
                for name, (pos, n, meta) in bind:
                    w = self.weights[name]
                    if w["size"] != n or w["dtype"] != {"F8_E4M3": "I8"}.get(
                        meta["dtype"], meta["dtype"]
                    ):
                        raise ValueError((name, w, meta))
                    start = w["abs_offset"]
                    f.seek(pos)
                    if f.readinto(memoryview(self.buf)[start : start + n]) != n:
                        raise ValueError("short weight read")
                    remaining.remove(name)
        if remaining:
            raise ValueError((self.name, prefix, remaining))

    def __call__(self, **bindings):
        for name, data in bindings.items():
            self.view(name)[:] = data
        if self.capture and not self.calls:
            with self.capture.open("wb") as f:
                if self.name == "embedding":
                    f.truncate(len(self.buf))
                    f.seek(self.row)
                    f.write(self.buf[self.row : self.row + 8192])
                    f.seek(self.slots["token"]["abs_offset"])
                    f.write(self.view("token"))
                else:
                    f.write(self.buf)
        start = time.perf_counter()
        status = self.fn(self.ptr, len(self.buf))
        if status:
            raise RuntimeError((self.name, status))
        self.calls += 1
        self.elapsed += time.perf_counter() - start
        return self


class Decoder:
    def __init__(self, root, capture=False):
        self.cp = Checkpoint()
        self.cfg = load(Path("config.json"))
        names = "embedding kda mla dense router shared shared_clamped expert expert_clamped skip_sum head"
        self.stages = {key: Stage(root / key, capture) for key in names.split()}
        self.state = {}
        self.position = 0
        self.capacity = len(self.stages["mla"].view("cache")) // (64 * 320 * 4)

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
            attention.bind(chunks, prefix)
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
                f.bind(chunks, prefix + "mlp.")
                y = f(hidden=z).view("down")
            else:
                router = s["router"]
                router.bind(chunks, prefix)
                ids = struct.unpack("<8i", router(hidden=z).view("ids"))
                if len(set(ids)) != 8 or min(ids) < 0 or max(ids) >= 512:
                    raise ValueError(ids)
                requests = {j: cp.prefetch([(i, j)]) for j in sorted(ids)}
                shared = s[
                    "shared_clamped"
                    if self.cfg["share_expert_swiglu_limit_list"][i]
                    else "shared"
                ]
                shared.bind(chunks, prefix + "mlp.shared_experts.")
                y = shared(hidden=z).view("down")
                expert = s[
                    "expert_clamped"
                    if self.cfg["expert_swiglu_limit_list"][i]
                    else "expert"
                ]
                for j, req in requests.items():
                    expert.bind(req, prefix + f"mlp.experts.{j}.")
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
            head.bind(cp.prefetch(["model.norm.weight", "lm_head.weight"]), "")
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
