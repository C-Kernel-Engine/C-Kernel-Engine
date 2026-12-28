"""One C request over trusted locally prepared memory-mapped banks."""

import argparse
import ctypes as c
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage import ROOT, Stage, load
from true_bpe_v8 import ByteBPE
from ranges import metadata
from banks import tag

SLOTS = {
    "embedding": "hidden token",
    "kda": "hidden post skip_sum past_q next_q past_k next_k past_v next_v cache next_cache",
    "mla": "hidden post skip_sum position cache next_cache",
    "dense": "hidden down",
    "router": "hidden ids routes",
    "shared": "hidden down",
    "shared_clamped": "hidden down",
    "expert": "hidden running accum route",
    "expert_clamped": "hidden running accum route",
    "skip_sum": "hidden skip branch",
    "head": "hidden scores_out prediction",
}
Size = c.c_size_t
Ptr = c.c_void_p
V = 157184


class Desc(c.Structure):
    _fields_ = [
        ("call", Ptr),
        ("size", Size),
        ("tag", c.c_ubyte * 16),
        ("offset", Size * 12),
    ]


class Stats(c.Structure):
    _fields_ = [
        ("elapsed", c.c_double),
        ("mapped", c.c_double),
        ("kernels", c.c_double),
        ("bytes", Size),
        ("hits", Size),
        ("minor", c.c_long),
        ("major", c.c_long),
        ("token", c.c_int),
        ("next", c.c_int),
        ("ids", (c.c_int * 8) * 72),
    ]


def describe(stage):
    offsets = [stage.slots[k]["abs_offset"] for k in SLOTS[stage.name].split()]
    if stage.name == "embedding":
        offsets.append(stage.weights["model.word_embeddings.weight"]["abs_offset"])
    mem = load(stage.folder / "layout.json")["memory"]
    return Desc(
        c.cast(stage.fn, Ptr),
        len(stage.buf),
        (c.c_ubyte * 16)(*tag(mem, "")[:16]),
        (Size * 12)(*offsets),
    )


def request(stages, root, fmt, limits, prompt, steps):
    n = len(prompt) + steps - 1
    capacity = len(stages["mla"].view("cache")) // (64 * 320 * 4)
    if (
        not prompt
        or any(type(x) is not int or not 0 <= x < V for x in prompt)
        or steps < 1
        or n > capacity
    ):
        raise ValueError("invalid prompt or context length")
    for name in ("expert", "expert_clamped"):
        expected = "I8" if fmt == "fp8" else fmt.upper()
        if stages[name].weights["gate_proj.weight"]["dtype"] != expected:
            raise ValueError("expert dtype does not match requested format")
    table = (Desc * len(SLOTS))(*(describe(stages[name]) for name in SLOTS))
    lib = c.CDLL(str(ROOT / "build/ling-session.so"))
    fn = lib.ck_stream_request
    fn.argtypes = [Ptr, Size, c.c_int, c.c_int, Ptr, Size, Size, Size] + [Ptr, Size] * 5
    fn.restype = c.c_int
    rows = (Stats * n)()
    scores = (c.c_float * (V * n))()
    emb, skip = stages["embedding"], stages["skip_sum"]
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        expert_fd = os.open(fmt, os.O_DIRECTORY | os.O_RDONLY, dir_fd=fd)
        try:
            rc = fn(
                table,
                len(table),
                fd,
                expert_fd,
                (c.c_int * len(prompt))(*prompt),
                len(prompt),
                n,
                capacity,
                (c.c_ubyte * len(limits))(*limits),
                len(limits),
                rows,
                n,
                scores,
                len(scores),
                emb.ptr,
                len(emb.buf),
                skip.ptr,
                len(skip.buf),
            )
        finally:
            os.close(expert_fd)
    finally:
        os.close(fd)
    if rc:
        raise RuntimeError(
            f"native request failed at layer {-100 - rc}"
            if rc <= -100
            else f"native request failed ({rc})"
        )
    return rows, memoryview(scores).cast("B")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("banks", type=Path)
    p.add_argument("--packed-stages", type=Path)
    p.add_argument(
        "--format", choices=["fp8", "iq1_s", "iq2_xxs", "iq3_xxs"], default="fp8"
    )
    p.add_argument(
        "--mlp-policy",
        choices=["config", "publisher"],
        default="config",
        help="publisher follows its Python MLP without config clamps",
    )
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    os.environ["LING_OFFLINE"] = "1"
    if (a.format == "fp8") != (a.packed_stages is None):
        p.error("packed formats require --packed-stages")
    for name, digest in (
        (
            "config.json",
            "df3f9883ca478ceefc4ffb0058815fdf33f5ef9b03e0a41f913f1095b0c34604",
        ),
        (
            "tokenizer.json",
            "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60",
        ),
    ):
        metadata(a.banks / name, digest)
    cfg = load(a.banks / "config.json")
    limits = (
        cfg["share_expert_swiglu_limit_list"][:72]
        + cfg["expert_swiglu_limit_list"][:72]
    )
    if a.mlp_policy == "publisher":
        limits = [0] * 144
    stages = {
        name: Stage(
            (
                a.packed_stages
                if a.packed_stages and name.startswith("expert")
                else a.bundle
            )
            / name,
            False,
        )
        for name in SLOTS
    }
    tok = ByteBPE(load(a.banks / "tokenizer.json"), gpt2=True)
    prompt = tok.encode(a.prompt).ids
    rows, scores = request(
        stages, a.banks, a.format, [bool(x) for x in limits], prompt, a.steps
    )
    a.output.mkdir(parents=True, exist_ok=True)
    for t, row in enumerate(rows):
        for i, ids in enumerate(row.ids):
            print(json.dumps(dict(step=t, layer=i, ids=list(ids) if i >= 4 else [])))
        (a.output / f"{t}.f32").write_bytes(scores[t * V * 4 : (t + 1) * V * 4])
        print(
            json.dumps(
                dict(
                    step=t,
                    token=row.token,
                    next_id=row.next,
                    seconds=row.elapsed,
                    mapping_seconds=row.mapped,
                    kernel_seconds=row.kernels,
                    new_mapping_bytes=row.bytes,
                    reused_mappings=row.hits,
                    minor_faults=row.minor,
                    major_faults=row.major,
                )
            )
        )
    tokens = prompt + [r.next for r in rows[len(prompt) - 1 :]]
    print(
        json.dumps(
            dict(
                prompt=prompt,
                tokens=tokens,
                text=tok.decode(tokens),
                format=a.format,
                mlp_policy=a.mlp_policy,
            )
        )
    )


if __name__ == "__main__":
    main()
