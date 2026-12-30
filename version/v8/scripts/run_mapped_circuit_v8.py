"""One C request over trusted locally prepared memory-mapped banks."""

import argparse
import ctypes as c
import json
import os
from pathlib import Path

import hashlib
import tempfile
import subprocess
from version.v8.scripts.checked_bundle_evidence_v8 import (
    digest_json,
    load_verified_checked_bundle,
)
from version.v8.scripts.mapped_stage_v8 import Stage, load
from version.v8.scripts.true_bpe_v8 import ByteBPE
from version.v8.scripts.codegen_mapped_request_v8 import lower

Size = c.c_size_t
Ptr = c.c_void_p


class Desc(c.Structure):
    _fields_ = [
        ("call", Ptr),
        ("size", Size),
        ("tag", c.c_ubyte * 16),
        ("arena", Ptr),
    ]


def stats_type(top, depth):
    class Stats(c.Structure):
        _fields_ = [
            ("elapsed", c.c_double),
            ("mapped", c.c_double),
            ("kernels", c.c_double),
            ("bytes", Size),
            ("hits", Size),
            ("expert_hits", Size),
            ("evictions", Size),
            ("expert_seconds", c.c_double),
            ("minor", c.c_long),
            ("major", c.c_long),
            ("token", c.c_int),
            ("next", c.c_int),
            ("ids", (c.c_int * top) * depth),
        ]

    return Stats


def request(stages, root, fmt, info, prompt, steps, expert_limit, lib):
    dims = info["dimensions"]
    Stats = stats_type(dims["top_k"], dims["depth"])
    V = info["vocab"]
    table = (Desc * len(stages))(
        *(
            Desc(
                c.cast(s.fn, Ptr),
                s.size,
                (c.c_ubyte * 16)(*s.tag),
                s.allocate() if j in info["scratch"] else None,
            )
            for j, s in enumerate(stages.values())
        )
    )
    n = len(prompt) + steps - 1
    fn = lib.ck_generated_request
    fn.argtypes = [
        Ptr,
        Size,
        c.c_int,
        c.c_int,
        Ptr,
        Size,
        Size,
        Size,
        Ptr,
        Size,
        Ptr,
        Size,
    ]
    fn.restype = c.c_int
    rows = (Stats * n)()
    scores = (c.c_float * (V * n))()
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
                expert_limit,
                rows,
                n,
                scores,
                len(scores),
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


def main(path):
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
    p.add_argument(
        "--mapping-budget-mib",
        type=int,
        help="bound concurrent file mappings across all layers",
    )
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--output", type=Path)
    a = p.parse_args()

    spec = load(path)
    V = spec["geometry"]["vocab"]
    for name in ("config", "tokenizer"):
        if (
            hashlib.sha256((a.banks / (name + ".json")).read_bytes()).hexdigest()
            != spec[name + "_sha256"]
        ):
            raise ValueError("metadata mismatch: " + name)
    cfg = load(a.banks / "config.json")
    routed = set()
    for item in spec["request"]["body"]:
        if "reduce" in item:
            rule = item["stage"]
            routed.update(
                [rule] if isinstance(rule, str) else [rule["normal"], rule["clamped"]]
            )
    stages = {
        name: Stage(
            (a.packed_stages if a.packed_stages and name in routed else a.bundle) / name
        )
        for name in spec["stages"]
    }
    tok = ByteBPE(load(a.banks / "tokenizer.json"), gpt2=True)
    prompt = tok.encode(a.prompt).ids
    if not prompt or a.steps < 1:
        p.error("empty prompt or invalid generation length")
    budget = None if a.mapping_budget_mib is None else a.mapping_budget_mib * 2**20
    source, info, mapping = lower(
        spec, cfg, stages, a.mlp_policy, a.format, len(prompt) + a.steps - 1, budget
    )
    info["vocab"] = V
    mapping["logit_bytes"] = (len(prompt) + a.steps - 1) * V * 4
    mapping["stage_arena_bytes"] = sum(stage.size for stage in stages.values())
    mapping["projection_dtypes"] = {
        name: sorted({w["dtype"] for w in stage.weights.values()})
        for name, stage in stages.items()
    }
    if a.plan_only:
        print(json.dumps(mapping))
        return
    if not a.output:
        p.error("--output required for generation")

    a.output.mkdir(parents=True, exist_ok=True)
    headers = Path(__file__).resolve().parents[1] / "src"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "request.c"
        so = src.with_suffix(".so")
        src.write_text(source)
        for file in (path, src, headers / "ck_mapped_bank.h"):
            info[file.name + "_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
        info["stage_identities"] = {
            name: hashlib.sha256(
                (stage.folder / "build-identity.json").read_bytes()
            ).hexdigest()
            for name, stage in stages.items()
        }
        digest = digest_json(info)
        identity = src.with_name("identity.c")
        identity.write_text(
            f'const char *ck_checked_bundle_build_identity(void){{return "{digest}";}}'
        )
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                "-Wl,-z,defs",
                "-I",
                str(headers),
                str(src),
                str(identity),
                "-o",
                str(so),
            ],
            check=True,
        )
        meta = src.with_suffix(".json")
        meta.write_text(
            json.dumps(
                dict(
                    identity_inputs=info,
                    build_identity_sha256=digest,
                    library_sha256=hashlib.sha256(so.read_bytes()).hexdigest(),
                ),
                indent=2,
            )
        )
        lib = load_verified_checked_bundle(
            so, meta, hashlib.sha256(meta.read_bytes()).hexdigest()
        )
        (a.output / "request-identity.json").write_bytes(meta.read_bytes())
        (a.output / "request.c").write_text(source)
        (a.output / "request.json").write_text(json.dumps(info, indent=2))
        rows, scores = request(
            stages,
            a.banks,
            a.format,
            info,
            prompt,
            a.steps,
            mapping["expert_limit_per_layer"],
            lib,
        )
    for t, row in enumerate(rows):
        for i, ids in enumerate(row.ids):
            print(
                json.dumps(
                    dict(step=t, layer=i, ids=list(ids) if i in info["groups"] else [])
                )
            )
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
                    expert_hits=row.expert_hits,
                    expert_evictions=row.evictions,
                    expert_seconds=row.expert_seconds,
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
                mapping_plan=mapping,
            )
        )
    )
