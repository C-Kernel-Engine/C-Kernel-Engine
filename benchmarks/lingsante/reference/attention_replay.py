"""Compare checked recurrent and MLA state against full CPU prefill."""

import argparse
import json
import os
from pathlib import Path
import struct
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from fp8_reference import Checkpoint, restore
from publisher_cpu import attention, components
from stage import Stage


@torch.inference_mode()
def check(root, source, count):
    os.environ["LING_OFFLINE"] = "1"
    torch.set_num_threads(3)
    cp = Checkpoint()
    api = components(source)
    cfg = SimpleNamespace(**json.loads(Path("config.json").read_bytes()))
    cfg._attn_implementation = "eager"
    torch.manual_seed(941)
    x = torch.randn(count, 4096) * 0.1
    for i, name in [(0, "kda"), (7, "mla")]:
        stage = Stage(root / name, False)
        prefix = f"model.layers.{i}."
        chunks = cp.prefetch([(i, None)])
        stage.bind(chunks, prefix)
        w = restore(cp.load(chunks), prefix)
        z = F.rms_norm(x, (4096,), w["input_layernorm"], 1e-6)
        expected = x + attention(api, cfg, i, z, w)
        state = {}
        outputs = []
        for t, row in enumerate(x):
            if name == "mla":
                state["position"] = struct.pack("<i", t)
            stage(hidden=memoryview(row.numpy()).cast("B"), **state)
            outputs.append(
                torch.frombuffer(stage.view("skip_sum"), dtype=torch.float32).clone()
            )
            state = {key: bytes(stage.view(out)) for key, out in stage.states.items()}
        actual = torch.stack(outputs)
        err = actual - expected
        result = dict(
            stage=name,
            positions=count,
            max_abs=err.abs().max().item(),
            relative_l2=(err.norm() / expected.norm()).item(),
        )
        print(json.dumps(result), flush=True)
        if (
            not torch.isfinite(actual).all()
            or result["relative_l2"] > 1e-5
            or result["max_abs"] > 1e-4
        ):
            raise ValueError(result)
        if name == "mla":
            capacity = len(stage.view("cache")) // (64 * 320 * 4)
            for bad in (-1, capacity):
                try:
                    stage(position=struct.pack("<i", bad))
                except RuntimeError:
                    continue
                raise ValueError("invalid position accepted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--positions", type=int, default=128)
    a = p.parse_args()
    check(a.root, a.source, a.positions)
