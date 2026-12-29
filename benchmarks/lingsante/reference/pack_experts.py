"""Offline GGML conversion only. No oracle or quantizer is linked into inference."""

import argparse
import ctypes as c
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import torch
from fp8_reference import Checkpoint, restore
from packed import FORMATS as IQ_FORMATS
from banks import cached, tag


FORMATS = {**IQ_FORMATS, "q4_k": (12, 144), "q6_k": (14, 210)}


def selected(log):
    for line in log.read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if row.get("ids"):
                choices = row["ids"]
                for ids in [choices] if isinstance(choices[0], int) else choices:
                    for j in ids:
                        if not (4 <= row["layer"] < 72 and 0 <= j < 512):
                            raise ValueError(row)
                        yield row["layer"], j


def quantizer(path):
    lib = c.CDLL(str(path.resolve()))
    quant = lib.ggml_quantize_chunk
    quant.argtypes = [
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_int64,
        c.c_int64,
        c.c_int64,
        c.c_void_p,
    ]
    quant.restype = c.c_size_t
    return quant


def encode(quant, pool, w, entry):
    kind, block = FORMATS[entry["dtype"].lower()]
    if w.device.type != "cpu" or not w.is_contiguous() or w.ndim != 2:
        raise ValueError("expected contiguous CPU matrix")
    n, k = w.shape
    if (
        min(n, k) <= 0
        or k % 256
        or n * (k // 256) * block != entry["size"]
        or w.dtype != torch.float32
        or not torch.isfinite(w).all()
    ):
        raise ValueError(entry)

    importance = torch.ones(k, dtype=torch.float32)
    buf = torch.empty(entry["size"], dtype=torch.uint8)

    def pack(row):
        return quant(
            kind,
            w.data_ptr(),
            buf.data_ptr(),
            row * k,
            min(64, n - row),
            k,
            importance.data_ptr(),
        )

    if sum(pool.map(pack, range(0, n, 64))) != buf.numel():
        raise ValueError("short quantized projection")
    return memoryview(buf.numpy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("ggml", type=Path)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all-cached", action="store_true")
    selection.add_argument(
        "--routes",
        type=Path,
        action="append",
        help="choose which experts to prepare; runtime computes dispatch independently",
    )
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    os.environ["LING_OFFLINE"] = "1"
    torch.set_num_threads(1)
    cp = Checkpoint()
    quant = quantizer(a.ggml)
    mem = json.loads((a.stages / "expert/layout.json").read_bytes())["memory"]
    entries = mem["weights"]["entries"]
    fmt = entries[0]["dtype"].lower()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.all_cached:
        keys = ((i, j) for i in range(4, 72) for j in range(512) if cached(cp, i, j))
    else:
        keys = sorted({key for log in a.routes for key in selected(log)})
        if not keys:
            p.error("no expert choices in trace")
    with ThreadPoolExecutor(a.threads) as pool:
        for idx, (i, j) in enumerate(keys):
            target = a.out / f"{i}-{j}.bin"
            if target.exists():
                with target.open("rb") as src:
                    header = src.read(32)
                if target.stat().st_size != mem["arena"]["total_size"] or header != tag(
                    mem, f"{i}-{j}"
                ):
                    raise ValueError(target)
                continue
            tensors = restore(
                cp.load(cp.prefetch([(i, j)])), f"model.layers.{i}.mlp.experts.{j}."
            )
            with tempfile.NamedTemporaryFile(dir=a.out, delete=False) as f:
                f.truncate(mem["arena"]["total_size"])
                f.write(tag(mem, f"{i}-{j}"))
                for entry in entries:
                    w = tensors[entry["name"].removesuffix(".weight")].contiguous()
                    if entry["dtype"].lower() != fmt:
                        raise ValueError(entry)
                    payload = encode(quant, pool, w, entry)
                    f.seek(entry["abs_offset"])
                    f.write(payload)
            os.replace(f.name, target)
            if idx % 32 == 0:
                print(fmt, idx, i, j, flush=True)


if __name__ == "__main__":
    main()
