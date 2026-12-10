"""Validate split INTELLECT-3 GGUFs and build a packed native token-to-logit arena."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import ctypes
import json
import math
import mmap
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version.v8.scripts.build_intellect3_text_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGUFError, GGUFReader, ggml_tensor_bytes, ggml_type_name, read_gguf_directory, validate_gguf_payload,
)

CONFIG = {
    "block_count": 46, "context_length": 131072, "embedding_length": 4096,
    "feed_forward_length": 10944, "attention.head_count": 96, "attention.head_count_kv": 8,
    "attention.key_length": 128, "attention.value_length": 128,
    "attention.layer_norm_rms_epsilon": 1e-5, "rope.dimension_count": 64, "rope.freq_base": 1000000.0,
    "expert_count": 128, "expert_used_count": 8, "expert_feed_forward_length": 1408,
    "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2,
    "expert_weights_scale": 1.0, "expert_weights_norm": True,
}
META = {"general.architecture", "general.alignment", "split.no", "split.count", "split.tensors.count",
        "glm4moe.rope.scaling.type", "glm4moe.rope.dimension_sections",
        *("glm4moe." + key for key in CONFIG)}


def read_sources(streams, sizes):
    """Read directories and validate spans against the supplied source extents."""
    if len(streams) != 2 or len(sizes) != 2:
        raise GGUFError("INTELLECT-3 Q3_K_XL requires both GGUF shards")
    tensors, sources, metadata = {}, {}, {}
    for shard, (stream, size) in enumerate(zip(streams, sizes, strict=True)):
        r = GGUFReader(stream)
        if r._read_exact(4) != b"GGUF" or r.u32() != 3:
            raise GGUFError(f"shard {shard}: expected GGUF v3")
        n_tensors, n_kv = r.u64(), r.u64()
        meta, spans, data_start = read_gguf_directory(r, n_kv, n_tensors, META)
        if (meta.get("split.no") != shard or meta.get("split.count") != 2
                or meta.get("split.tensors.count") != 780):
            raise GGUFError(f"shard {shard}: split order or tensor count differs")
        validate_gguf_payload(spans, data_start, meta.get("general.alignment", 32), size,
                              require_known_sizes=True)
        for key, value in meta.items():
            if key not in ("split.no", "general.alignment") and key in metadata and metadata[key] != value:
                raise GGUFError(f"shard {shard}: conflicting metadata {key}")
        metadata.update(meta)
        for name, tensor in spans.items():
            if name in tensors:
                raise GGUFError(f"duplicate tensor across splits: {name}")
            tensors[name] = tensor
            sources[name] = (shard, data_start + tensor.offset)
    if len(tensors) != 780 or metadata.get("general.architecture") != "glm4moe":
        raise GGUFError("unexpected GLM MoE architecture or tensor count")
    if (metadata.get("glm4moe.rope.scaling.type") not in (None, "none")
            or any(metadata.get("glm4moe.rope.dimension_sections", []))):
        raise GGUFError("scaled or multidimensional RoPE is not supported by this circuit")
    for key, expected in CONFIG.items():
        got = metadata.get("glm4moe." + key)
        valid = (type(got) is float and math.isclose(got, expected, rel_tol=1e-7)
                 if type(expected) is float else type(got) is type(expected) and got == expected)
        if not valid:
            raise GGUFError(f"glm4moe.{key}: expected {expected!r}, got {got!r}")
    return tensors, sources


def build_plan(tensors, capacity):
    formats = []
    for layer in range(1, CONFIG["block_count"]):
        prefix = f"blk.{layer}.ffn_"
        try:
            down = ggml_type_name(tensors[prefix + "down_exps.weight"].ggml_type)
            shared = tuple(ggml_type_name(tensors[prefix + role + "_shexp.weight"].ggml_type)
                           for role in ("gate", "up", "down"))
        except KeyError as error:
            raise GGUFError(f"missing expert tensor: {error.args[0]}") from error
        formats.append((down, shared))
    graph, config, declarations = build_circuit(capacity, formats)
    entries = bind_entries(tensors, declarations)
    return {"config": config, "entries": entries, "quant_summary": {}, "template": graph}, formats


def bind_entries(tensors, declarations):
    if set(tensors) != set(declarations):
        raise GGUFError(f"tensor roles differ: missing={sorted(declarations.keys() - tensors.keys())}, "
                        f"unexpected={sorted(tensors.keys() - declarations.keys())}")
    offset = 4096
    entries = []
    for name, (shape, dtype) in declarations.items():
        tensor = tensors[name]
        if tuple(reversed(tensor.dims)) != tuple(shape) or ggml_type_name(tensor.ggml_type) != dtype:
            raise GGUFError(f"{name}: GGUF geometry/storage disagrees with the circuit declaration")
        count = ggml_tensor_bytes(tensor)
        offset = (offset + 63) & ~63
        entries.append({"name": name, "shape": shape, "dtype": dtype, "size": count, "file_offset": offset})
        offset += count
    return entries


def materialize(path, layout, streams, sources):
    """Copy packed payload spans with bounded buffers, never a dense weight copy."""
    memory = layout["memory"]
    total = memory["arena"]["total_size"]
    if shutil.disk_usage(path.parent).free < total:
        raise OSError(f"packed arena requires {total} bytes of free disk space")
    with path.open("xb") as out:
        out.truncate(total)
        for entry in memory["weights"]["entries"]:
            shard, offset = sources[entry["name"]]
            source = streams[shard]
            source.seek(offset)
            out.seek(entry["abs_offset"])
            remaining = entry["size"]
            while remaining:
                data = source.read(min(8 * 1024 * 1024, remaining))
                if not data:
                    raise GGUFError(f"{entry['name']}: source became truncated during import")
                out.write(data)
                remaining -= len(data)


def token_logits(run, arena, layout, vocab, expert_count, token_ids):
    """Host-side token and position orchestration; the model stays in generated C."""
    import numpy as np

    buffers = {entry["name"]: entry for entry in layout["memory"]["activations"]["buffers"]}

    def view(name, count, dtype):
        return np.ndarray((count,), dtype, buffer=arena, offset=buffers[name]["abs_offset"])

    for name in buffers:
        if name.endswith("_expert_slots"):
            view(name, expert_count, np.int32)[:] = np.arange(expert_count, dtype=np.int32)
    for position, token_id in enumerate(token_ids):
        if not 0 <= token_id < vocab:
            raise ValueError(f"token id {token_id} is outside the vocabulary")
        view("text_token_id", 1, np.int32)[0] = token_id
        status = run(arena, len(arena), position)
        if status:
            raise RuntimeError(f"generated entry failed at position {position}: {status}")
        yield view("text_logits", vocab, np.float32).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs=2, type=Path, metavar="GGUF")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--build-dir", type=Path, help="new directory for generated C and optional packed arena")
    parser.add_argument("--materialize", action="store_true", help="copy the installed GGUF payload into the planned arena")
    parser.add_argument("--token-id", type=int, action="append", default=[], help="force one token, in sequence order")
    args = parser.parse_args()
    if (args.materialize and not args.build_dir) or (args.token_id and not args.materialize):
        parser.error("--token-id requires --materialize and --materialize requires --build-dir")
    if len(args.token_id) > args.capacity:
        parser.error("token sequence exceeds cache capacity")
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in args.shards]
        tensors, sources = read_sources(streams, [GGUFReader(file).file_size() for file in streams])
        plan, formats = build_plan(tensors, args.capacity)
        print(json.dumps({"tensors": len(tensors), "layers": list(enumerate(formats, 1)),
                          "packed_weight_bytes": sum(w["size"] for w in plan["entries"])}), flush=True)
        if args.build_dir:
            folder = args.build_dir
            folder.mkdir(parents=True, exist_ok=False)
            layout, _, _, _, run = compile_native_graph(folder, plan, plan["template"])
        if args.materialize:
            partial, final = folder / "arena.partial", folder / "arena.bin"
            try:
                materialize(partial, layout, streams, sources)
                partial.rename(final)
            finally:
                partial.unlink(missing_ok=True)
        if args.token_id:
            import numpy as np

            with final.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
                arena = (ctypes.c_uint8 * len(mapped)).from_buffer(mapped)
                try:
                    logits = token_logits(run, arena, layout, plan["config"]["vocab_size"],
                                          CONFIG["expert_count"], args.token_id)
                    try:
                        for position, row in enumerate(logits):
                            print(json.dumps({"position": position, "argmax": int(np.argmax(row)),
                                              "min_logit": float(row.min()), "max_logit": float(row.max())}))
                    finally:
                        logits.close()
                finally:
                    del arena


if __name__ == "__main__":
    main()
