"""Build private file-backed arenas for the checked streaming decoder."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from stage import Stage, load
from ranges import Checkpoint


def tag(stage, key):
    # Detect swapped files or stale layouts. This does not authenticate the weights.
    return hashlib.sha256(json.dumps(stage, sort_keys=True).encode()).digest()[
        :16
    ] + key.encode("ascii").ljust(16, b"\0")


def publish(folder, key, stage):
    layout = load(stage.folder / "layout.json")["memory"]
    with NamedTemporaryFile(dir=folder, delete=False) as f:
        f.truncate(len(stage.buf))
        f.write(tag(layout, key))
        for w in stage.weights.values():
            start = w["abs_offset"]
            if start < 32:
                raise ValueError(w)
            f.seek(start)
            f.write(memoryview(stage.buf)[start : start + w["size"]])
    os.replace(f.name, folder / (key + ".bin"))


def cached(cp, i, j):
    return all(Path(f"{f}.{a}-{b}").is_file() for f, a, b, _ in cp.groups[i, j])


def prepare(root, dest, extend=False):
    os.environ["LING_OFFLINE"] = "1"
    cp = Checkpoint()
    cfg = load(Path("config.json"))
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder = dest / "fp8"
    folder.mkdir(exist_ok=True)
    names = (
        "kda mla dense shared shared_clamped router expert expert_clamped head".split()
    )
    stages = {s: Stage(root / s, False) for s in names}
    if extend and not (dest / "head.bin").is_file():
        raise ValueError("prepare shared weights first")
    for src in ["config.json", "tokenizer.json"]:
        (dest / src).write_bytes(Path(src).read_bytes())
    [(file, start, end, _)] = cp.groups["model.word_embeddings.weight"]
    for path in Path.cwd().glob(file + ".*-*"):
        if not path.name[-1].isdigit() or path.stat().st_size != 8192:
            continue
        a, b = map(int, path.name.removeprefix(file + ".").split("-"))
        if start <= a < b <= end and b - a == 8192 and (a - start) % 8192 == 0:
            (dest / f"token-{(a - start) // 8192}.bin").write_bytes(path.read_bytes())
    for i in range(72):
        prefix = f"model.layers.{i}."
        if not extend:
            chunks = cp.prefetch([(i, None)])
            ops = [("attention", "mla" if i % 8 == 7 else "kda", "")]
            if i < 4:
                ops.append(("ffn", "dense", "mlp."))
            else:
                name = (
                    "shared_clamped"
                    if cfg["share_expert_swiglu_limit_list"][i]
                    else "shared"
                )
                ops.extend(
                    [("router", "router", ""), ("ffn", name, "mlp.shared_experts.")]
                )
            for key, name, suffix in ops:
                s = stages[name]
                s.bind(chunks, prefix + suffix)
                publish(dest, f"{key}-{i}", s)
        if i < 4:
            continue
        expert = stages[
            "expert_clamped" if cfg["expert_swiglu_limit_list"][i] else "expert"
        ]
        for j in range(512):
            if extend and (folder / f"{i}-{j}.bin").exists():
                continue
            if not cached(cp, i, j):
                continue
            expert.bind(cp.prefetch([(i, j)]), prefix + f"mlp.experts.{j}.")
            publish(folder, f"{i}-{j}", expert)
        if i % 8 == 7:
            print(i, flush=True)
    if extend:
        return
    head = stages["head"]
    head.bind(cp.prefetch(["model.norm.weight", "lm_head.weight"]), "")
    publish(dest, "head", head)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--extend", action="store_true", help="add newly cached embeddings and experts"
    )
    a = p.parse_args()
    prepare(a.stages, a.dest, a.extend)
