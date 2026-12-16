"""Replay every published SoloSpec adapter pair on supplied synthetic projection operands."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from version.v8.scripts.compile_checked_bundle_v8 import SharedWeightArena, compile_checked_weight_graph
from version.v8.scripts.lightning_mtp_v8 import adapter_projection

REVISION = "8f01660ad4665bd330d83f98b753b968b716b4a3"
DIGESTS = {
    "adapter_model.safetensors": "9790ef6b8ccc42b70e22ef8f7564dc792d60cba3aa5123636eecfca91353f891",
    "adapter_config.json": "95add979173f61b5517c2dcdd32f5787cc48efbf97daa3551892531214d550c8",
    "solospec_config.json": "170fb03e745aadddc46a6779d034a288874d38927b8702bcfbc8f47867fde69c",
}


def draft_width(schedule):
    """One pending token plus the proposed tree nodes in NVIDIA's eager reference."""
    count = schedule["litetree_num_drafts"]
    if (schedule["litetree_enabled"] is not True or type(count) is not int or count <= 0
            or count + 1 != len(schedule["moe_shared_row_weights"])
            or count + 1 > schedule["block_size"]):
        raise ValueError("inconsistent SoloSpec draft width")
    return count + 1


def replay(root, output):
    for name, sha in DIGESTS.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"unexpected SoloSpec input {name}")
    config = json.loads((root / "adapter_config.json").read_text())
    schedule = json.loads((root / "solospec_config.json").read_text())
    rows, rank = draft_width(schedule), config["r"]
    scale = config["lora_alpha"] / rank
    rng = np.random.default_rng(17)
    checks, compiled = {}, {}
    output.mkdir()
    with safe_open(root / "adapter_model.safetensors", framework="pt") as f:
        prefixes = sorted(k.removesuffix(".lora_A.weight") for k in f.keys() if k.endswith(".lora_A.weight"))
        if len(prefixes) != 70 or set(f.keys()) != {p + f".lora_{k}.weight" for p in prefixes for k in "AB"}:
            raise ValueError("unexpected adapter inventory")
        for prefix in prefixes:
            a, b = (f.get_tensor(prefix + f".lora_{k}.weight") for k in "AB")
            width, channels = a.shape[1], b.shape[0]
            if (a.shape[0] != rank or b.shape[1] != rank or a.dtype != torch.float32
                    or b.dtype != torch.float32 or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
                raise ValueError(f"invalid adapter at {prefix}")
            key = (width, channels)
            if key not in compiled:
                folder = output / f"{width}-{channels}"
                folder.mkdir()
                graph = adapter_projection(rows, width, rank, channels)
                shared = SharedWeightArena()
                run = compile_checked_weight_graph(folder, graph.circuit,
                        {"down.weight": a.numpy(), "delta.weight": (scale * b).numpy()},
                        graph.weights, shared_arena=shared)
                compiled[key] = shared, run
            shared, (fn, arena, view, _) = compiled[key]
            shared.weights["down.weight"][:] = a.numpy()
            shared.weights["delta.weight"][:] = (scale * b).numpy()
            x = torch.from_numpy(rng.standard_normal((rows, width), dtype=np.float32))
            base = torch.from_numpy(rng.standard_normal((rows, channels), dtype=np.float32))
            view("input")[:] = x.numpy()
            view("frozen")[:] = base.numpy()
            if fn(arena, len(arena)):
                raise RuntimeError(prefix)
            down = x.double() @ a.double().T
            delta = (down @ b.double().T) * scale
            errors = {}
            for name, ref in (("down", down), ("delta", delta), ("draft", base + delta), ("frozen", base)):
                actual = torch.from_numpy(view(name))
                tol = 0 if name == "frozen" else 2e-5
                torch.testing.assert_close(actual, ref.float(), rtol=tol, atol=tol)
                errors[name] = float((actual - ref.float()).abs().max())
            checks[prefix] = errors
    skipped = set(schedule["skip_layers"])
    active = [p for p in checks if ".".join(p.split(".")[2:5]) not in skipped]
    report = dict(revision=REVISION, rows=rows, rank=rank, scale=scale, checks=checks,
                  active_adapter_pairs=len(active), skipped_adapter_pairs=len(checks) - len(active),
                  scope="all isolated adapters including skipped layers, synthetic frozen outputs")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(checks), max(max(v.values()) for v in checks.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    replay(args.root, args.output)
