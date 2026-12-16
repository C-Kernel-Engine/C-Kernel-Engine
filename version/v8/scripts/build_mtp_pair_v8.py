"""Package two checked token graphs into a standalone Linux CPU replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import ROOT, compile_native_graph
from version.v8.scripts.checked_execution_exports_v8 import load_exports
from version.v8.scripts.mtp_packing_v8 import pack, packed_graph, storage_bytes
from version.v8.scripts.mimo_mtp_v8 import dense_decoder


def checkpoint_reader(folder):
    """Use the converter's validated directory and stream BF16 rows without torch."""
    from version.v8.scripts.convert_safetensors_to_bump_v8 import _load_safetensors_headers
    headers = _load_safetensors_headers(folder)
    shards = {}
    for path in {item.shard for item in headers.values()}:
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            shards[path] = (8 + length, json.loads(f.read(length)))

    def raw_tensor(key, shape, storage, dtype):
        item = headers[key]
        base, tensors = shards[item.shard]
        start, end = tensors[key]["data_offsets"]
        if item.shape != shape or item.dtype != storage or end-start != np.dtype(dtype).itemsize*math.prod(shape):
            raise ValueError(f"unexpected checkpoint layout for {key}")
        return np.memmap(item.shard, mode="r", offset=base+start, dtype=dtype, shape=tuple(shape))

    def read(key, shape):
        if headers[key].dtype == "F8_E4M3":
            from version.v8.scripts.deepseek_mtp_v8 import expand_e4m3
            if len(shape) != 2:
                raise ValueError("expected a block-scaled matrix")
            scales = raw_tensor(key+"_scale_inv", [(n+127)//128 for n in shape], "F32", "<f4")
            yield from expand_e4m3(raw_tensor(key, shape, "F8_E4M3", "u1"), scales)
            return
        dtype = "<f4" if key.endswith(".e_score_correction_bias") else "<u2"
        storage = "F32" if dtype == "<f4" else "BF16"
        raw = raw_tensor(key, shape, storage, dtype)
        for i in range(0, len(raw), 1024):
            yield raw[i:i+1024] if dtype == "<f4" else (raw[i:i+1024].astype("<u4") << 16).view("<f4")

    return read


def compile_entry(folder, role, graph, config, reader):
    folder.mkdir()
    entries = []
    offset = 0
    for key, (shape, dtype) in graph.weights.items():
        size = storage_bytes(shape, dtype)
        offset = (offset + 63) & ~63
        entries.append(dict(name=key, shape=shape, dtype=dtype, size=size, file_offset=offset))
        offset += size
    source = dict(config=config, entries=entries, quant_summary={}, template=graph.circuit)
    path = folder / "circuit.json"
    path.write_text(json.dumps(graph.circuit))
    layout, _, _, lib, _ = compile_native_graph(folder, source, path)
    exports = load_exports(folder, lib)
    params = [(p["c_type"], p["name"]) for p in exports["entry_parameters"]]
    if params != [("uint8_t *", "arena"), ("size_t", "arena_bytes"), ("size_t", "position")]:
        raise ValueError("expected append-position entry")
    fn = exports["entries"][role]
    width = config["embed_dim"]
    ports = exports["ports"]
    offsets = []
    for name, dtype, shape in (("anchor", "i32", [1]), ("predecessor", "fp32", [1, width]),
                               ("feedback", "fp32", [1, width]), ("candidate", "i32", [1])):
        if name == "predecessor" and name not in ports:
            offsets.append(0)
            continue
        port = ports[name]
        written = port["buffer"] in exports["entry_writes"][fn]
        if (port["dtype"] != dtype or port["shape"] != shape or port["offset"] % 4
                or written != (name in ("feedback", "candidate"))):
            raise ValueError("incompatible decoder port " + name)
        offsets.append(port["offset"])
    arena = exports["arena_bytes"]
    with (folder.parent / (role+".bin")).open("xb") as out:
        out.truncate(arena)
        for item in layout["memory"]["activations"]["buffers"]:
            if item["name"] == "expert_slots":
                count, = graph.buffers["expert_slots"]["shape"]
                if item["size"] < count*4:
                    raise ValueError("invalid expert bank index capacity")
                out.seek(item["abs_offset"])
                np.arange(count, dtype="<i4").tofile(out)
        for item in layout["memory"]["weights"]["entries"]:
            key = item["name"]
            shape, dtype = graph.weights[key]
            out.seek(item["abs_offset"])
            rows = 0
            for a in reader(key, shape):
                if (a.dtype != np.dtype("<f4") or a.ndim != len(shape) or list(a.shape[1:]) != shape[1:]
                        or not 0 < len(a) <= shape[0]-rows or not np.isfinite(a).all()):
                    raise ValueError("invalid slice for " + key)
                pack(a, dtype).tofile(out)
                rows += len(a)
            if rows != shape[0] or out.tell() != item["abs_offset"] + storage_bytes(shape, dtype):
                raise ValueError("short read for " + key)
    args = ", ".join(map(str, [fn, arena, *offsets, width, "NULL"]))
    declaration = (f"int {fn}(uint8_t *, size_t, size_t);\n"
                   f"static binding {role} = {{{args}}};\n")
    return declaration, set(json.loads((folder/"build-identity.json").read_text())["source_sha256"])


def package(folder, target, draft, readers, *, packed=False, q8_activations=False):
    if q8_activations and not packed:
        raise ValueError("Q8 activations require packed weights")
    folder.mkdir(parents=True)
    t, d = target[1], draft[1]
    conditioned = "predecessor" in draft[0].circuit["execution_exports"]["ports"]
    if ("predecessor" in target[0].circuit["execution_exports"]["ports"]
            or t["vocab_size"] != d["vocab_size"] or t["context_length"] != d["context_length"]
            or (conditioned and t["embed_dim"] != d["embed_dim"])):
        raise ValueError("incompatible MTP pair")
    capacity, vocab = t["context_length"], t["vocab_size"]
    if any(type(i) is not int or not 0 < i < 2**31 for i in (capacity, vocab)):
        raise ValueError("invalid bounds")
    header = f"#define CAPACITY {capacity}u\n#define VOCAB {vocab}u\n#define CONDITIONED {int(conditioned)}\n"
    sources = set()
    for role, graph, read in zip(("target", "draft"), (target, draft), readers, strict=True):
        if packed:
            graph = (packed_graph(graph[0], q8_activations=q8_activations), graph[1])
        declaration, providers = compile_entry(folder / role, role, *graph, read)
        sources.update(providers)
        header += declaration
    (folder/"pair_layout.h").write_text(header)
    link_pair(folder, sources, capacity)


def link_pair(folder, sources, capacity):
    (folder/"SHA256SUMS").unlink(missing_ok=True)
    from version.v8.scripts.mtp_verify_v8 import emit_verify
    count = emit_verify(folder/"target", capacity)
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-static", f"-DCK_PACKET_OPS={count}",
                    "-ffp-contract=off", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
                    "-I", ROOT/"include", "-I", folder, ROOT/"src/runtime/checked_mtp_cli.c",
                    ROOT/"src/runtime/checked_mtp_decode.c", folder/"verify.c",
                    folder/"draft/generated.c", *(ROOT/p for p in sorted(sources)), "-lm", "-lpthread",
                    "-o", folder/"decode"], check=True)
    publish_manifest(folder)


def publish_manifest(folder):
    """Make all three digests visible together after the pair is ready."""
    staging = folder/".SHA256SUMS.tmp"
    stream = staging.open("x")
    try:
        with stream as manifest:
            for name in ("decode", "target.bin", "draft.bin"):
                with (folder/name).open("rb") as f:
                    print(hashlib.file_digest(f, "sha256").hexdigest(), name, file=manifest)
        staging.replace(folder/"SHA256SUMS")
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=128)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--q8-activations", action="store_true", help="use Q8 inputs to packed linear projections")
    args = parser.parse_args()
    c = json.loads((args.checkpoint/"config.json").read_text())
    read = checkpoint_reader(args.checkpoint)
    if c["model_type"] == "deepseek_v3":
        from version.v8.scripts.deepseek_mtp_v8 import deepseek_decoder
        from version.v8.scripts.glm_mtp_v8 import glm_reader
        build = deepseek_decoder
        read = glm_reader(c, read)
    elif c["model_type"] in ("glm4_moe_lite", "glm4_moe"):
        from version.v8.scripts.glm_mtp_v8 import glm_decoder, glm_reader
        build = glm_decoder
        read = glm_reader(c, read)
    else:
        build = dense_decoder
    package(args.output, build(c, args.capacity, draft=False),
            build(c, args.capacity, draft=True), (read, read), packed=args.packed,
            q8_activations=args.q8_activations)
