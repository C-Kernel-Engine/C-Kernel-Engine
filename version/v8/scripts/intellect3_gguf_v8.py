"""Validate split INTELLECT-3 GGUFs and build a packed native token-to-logit arena."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from functools import partial
import json
import math
import mmap
from pathlib import Path
import shutil
import sys
import time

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


def read_sources(streams, sizes, *, chat_metadata=None):
    """Read directories and validate spans against the supplied source extents."""
    if len(streams) != 2 or len(sizes) != 2:
        raise GGUFError("INTELLECT-3 requires both GGUF shards")
    tensors, sources, metadata = {}, {}, {}
    for shard, (stream, size) in enumerate(zip(streams, sizes, strict=True)):
        r = GGUFReader(stream)
        if r._read_exact(4) != b"GGUF" or r.u32() != 3:
            raise GGUFError(f"shard {shard}: expected GGUF v3")
        n_tensors, n_kv = r.u64(), r.u64()
        read_chat = shard == 0 and chat_metadata is not None
        wanted = META
        if read_chat:
            from version.v8.scripts.intellect3_chat_v8 import GGUF_TOKENIZER_FIELDS
            wanted = META | GGUF_TOKENIZER_FIELDS
        meta, spans, data_start = read_gguf_directory(r, n_kv, n_tensors, wanted)
        if read_chat:
            chat_metadata.update((key, meta.pop(key)) for key in GGUF_TOKENIZER_FIELDS if key in meta)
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
    def dtype(name):
        if name not in tensors:
            raise GGUFError(f"missing tensor: {name}")
        return ggml_type_name(tensors[name].ggml_type)

    roles = ("gate", "up", "down")
    formats, gates, attention = [], [], []
    for layer in range(CONFIG["block_count"]):
        attention.append({role: dtype(f"blk.{layer}.attn_{role}.weight")
                          for role in ("q", "k", "v", "output")})
        if layer:
            prefix = f"blk.{layer}.ffn_"
            gate = dtype(prefix + "gate_exps.weight")
            if gate != dtype(prefix + "up_exps.weight"):
                raise GGUFError(f"blk.{layer}: expert gate/up storage must match")
            gates.append(gate)
            formats.append((dtype(prefix + "down_exps.weight"),
                            tuple(dtype(prefix + role + "_shexp.weight") for role in roles)))
    try:
        graph, config, declarations = build_circuit(
            capacity, formats, attention_formats=attention, routed_gate_formats=gates,
            dense_types=tuple(dtype(f"blk.0.ffn_{role}.weight") for role in roles),
            embedding_type=dtype("token_embd.weight"), output_type=dtype("output.weight"),
        )
    except ValueError as error:
        raise GGUFError(str(error)) from error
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


def direct_shard_plan(plan, sources):
    """Preserve source-relative byte positions within page-aligned shard regions."""
    page = mmap.PAGESIZE
    ends = [0, 0]
    for entry in plan["entries"]:
        shard, offset = sources[entry["name"]]
        ends[shard] = max(ends[shard], offset + entry["size"])
    if not all(ends):
        raise ValueError("direct mapping requires weights in both shards")
    starts = [0, (ends[0] + page - 1) // page * page]
    entries = []
    for entry in plan["entries"]:
        shard, offset = sources[entry["name"]]
        entries.append({**entry, "file_offset": starts[shard] + offset})
    return {**plan, "entries": entries}, tuple(zip(starts, ends))


class ArenaShard(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int), ("offset", ctypes.c_size_t), ("payload_end", ctypes.c_size_t)]


@contextmanager
def mapped_shards(library, layout, plan, streams, spans):
    memory = layout["memory"]
    if {e["name"]: e["abs_offset"] for e in memory["weights"]["entries"]} != {
            e["name"]: e["file_offset"] for e in plan["entries"]}:
        raise RuntimeError("generated weight offsets no longer match the shard mapping")
    if memory["arena"]["activations_base"] < max(offset + end for offset, end in spans):
        raise RuntimeError("activations overlap the mapped weight extent")
    map_arena = library.ck_map_shard_arena
    map_arena.argtypes = [ctypes.c_size_t, ctypes.POINTER(ArenaShard), ctypes.c_size_t]
    map_arena.restype = ctypes.c_void_p
    unmap = library.ck_unmap_shard_arena
    unmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    unmap.restype = ctypes.c_int
    size = memory["arena"]["total_size"]
    ranges = (ArenaShard * len(spans))(
        *(ArenaShard(file.fileno(), start, end) for file, (start, end) in zip(streams, spans, strict=True)))
    addr = map_arena(size, ranges, len(ranges))
    if addr is None:
        raise OSError("could not reserve and map the planned GGUF arena")
    try:
        yield (ctypes.c_uint8 * size).from_address(addr)
    finally:
        if unmap(addr, size) != 0:
            raise OSError("could not release the mapped GGUF arena")


def token_logits(run, arena, layout, vocab, expert_count, token_ids, *, greedy_steps=0):
    """Host-side token and position orchestration; the model stays in generated C."""
    import numpy as np

    buffers = {entry["name"]: entry for entry in layout["memory"]["activations"]["buffers"]}

    def view(name, count, dtype):
        return np.ndarray((count,), dtype, buffer=arena, offset=buffers[name]["abs_offset"])

    for name in buffers:
        if name.endswith("_expert_slots"):
            view(name, expert_count, np.int32)[:] = np.arange(expert_count, dtype=np.int32)
    if greedy_steps < 0 or (greedy_steps and not token_ids):
        raise ValueError("greedy continuation requires forced input and a nonnegative step count")
    next_token = None
    for position in range(len(token_ids) + greedy_steps):
        token_id = token_ids[position] if position < len(token_ids) else next_token
        if not 0 <= token_id < vocab:
            raise ValueError(f"token id {token_id} is outside the vocabulary")
        view("text_token_id", 1, np.int32)[0] = token_id
        status = run(arena, len(arena), position)
        if status:
            raise RuntimeError(f"generated entry failed at position {position}: {status}")
        row = view("text_logits", vocab, np.float32).copy()
        if not np.isfinite(row).all():
            raise RuntimeError(f"generated logits are nonfinite at position {position}")
        if greedy_steps:
            next_token = int(row.argmax())
        yield row


def run_and_record(run, arena, layout, vocab, token_ids, greedy_steps, output):
    import numpy as np

    rows = token_logits(run, arena, layout, vocab, CONFIG["expert_count"], token_ids,
                        greedy_steps=greedy_steps)
    try:
        predicted = None
        for position in range(len(token_ids) + greedy_steps):
            started = time.perf_counter()
            row = next(rows)
            elapsed = time.perf_counter() - started
            if output is not None:
                output.write(row.astype("<f4", copy=False).tobytes())
            argmax = int(np.argmax(row))
            print(json.dumps({"position": position,
                              "token_id": token_ids[position] if position < len(token_ids) else predicted,
                              "argmax": argmax, "elapsed_seconds": elapsed,
                              "min_logit": float(row.min()), "max_logit": float(row.max())}), flush=True)
            predicted = argmax
    finally:
        rows.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", nargs=2, type=Path, metavar="GGUF")
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--build-dir", type=Path, help="new directory for generated C and optional packed arena")
    parser.add_argument("--materialize", action="store_true", help="copy the installed GGUF payload into the planned arena")
    parser.add_argument("--direct-map", action="store_true", help="map original shards without copying the weight arena")
    parser.add_argument("--token-id", type=int, action="append", default=[], help="force one token, in sequence order")
    parser.add_argument("--greedy-steps", type=int, default=0, help="additional greedy decode calls after the forced IDs")
    parser.add_argument("--logits-out", type=Path, help="new binary file of full FP32 vocabulary rows")
    parser.add_argument("--chat-assets", type=Path, help="pinned publisher tokenizer/template directory")
    parser.add_argument("--prompt", action="append", default=[],
                        help="one user turn; repeat for independent requests in the same mapped process")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="greedy text output budget")
    parser.add_argument("--prepare-only", action="store_true",
                        help="report publisher text and token IDs without building or running the model")
    parser.add_argument("--loopback-port", type=int, help="serve experimental local SSE on 127.0.0.1")
    args = parser.parse_args()
    serve = args.loopback_port is not None
    if serve and (args.prompt or not args.direct_map or not 1 <= args.loopback_port <= 65535):
        parser.error("--loopback-port requires --direct-map and excludes explicit prompts")
    if (bool(args.prompt) or serve) != bool(args.chat_assets) or (
            args.prompt and (args.token_id or args.max_new_tokens < 1
                             or (not args.direct_map and not args.prepare_only))):
        parser.error("text requests require --prompt, --chat-assets and --direct-map or --prepare-only")
    if serve and args.token_id:
        parser.error("--loopback-port cannot run forced-token replay")
    if args.prepare_only and (not args.prompt or args.build_dir or args.materialize or args.direct_map):
        parser.error("--prepare-only requires text requests and does not build or map an arena")
    if args.materialize and args.direct_map:
        parser.error("choose either --materialize or --direct-map")
    storage = args.materialize or args.direct_map
    if (storage and not args.build_dir) or (args.token_id and not storage):
        parser.error("choose a storage path and a new build directory for token execution")
    if (args.logits_out or args.greedy_steps) and not args.token_id:
        parser.error("logit output and continuation require forced token IDs")
    if args.greedy_steps < 0 or len(args.token_id) + args.greedy_steps > args.capacity:
        parser.error("token sequence exceeds cache capacity")
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in args.shards]
        chat_metadata = {} if args.chat_assets else None
        tensors, sources = read_sources(streams, [GGUFReader(file).file_size() for file in streams],
                                        chat_metadata=chat_metadata)
        if args.chat_assets:
            from version.v8.scripts.intellect3_chat_v8 import PublisherChat, REVISION, generate_request
            chat = PublisherChat(args.chat_assets, chat_metadata)
            prepared = [chat.prepare(prompt) for prompt in args.prompt]
            if args.prepare_only:
                for index, (rendered, ids) in enumerate(prepared):
                    print(json.dumps({"request": index, "publisher_revision": REVISION,
                                      "rendered_prompt": rendered, "prompt_ids": ids,
                                      "stop_token_ids": sorted(chat.stop_ids)}))
                return
            for _, ids in prepared:
                if len(ids) + args.max_new_tokens - 1 > args.capacity:
                    parser.error("text prompt and decode budget exceed cache capacity")
        plan, formats = build_plan(tensors, args.capacity)
        print(json.dumps({"tensors": len(tensors), "layers": list(enumerate(formats, 1)),
                          "packed_weight_bytes": sum(w["size"] for w in plan["entries"])}), flush=True)
        if args.build_dir:
            folder = args.build_dir
            folder.mkdir(parents=True, exist_ok=False)
            support, exports = (), ()
            if args.direct_map:
                plan, spans = direct_shard_plan(plan, sources)
                support = ("src/runtime/checked_shard_arena.c",)
                exports = ("ck_map_shard_arena", "ck_unmap_shard_arena")
            layout, _, _, library, run = compile_native_graph(
                folder, plan, plan["template"], runtime_sources=support, extra_exports=exports)
        if args.materialize:
            staging, final = folder / "arena.partial", folder / "arena.bin"
            try:
                materialize(staging, layout, streams, sources)
                staging.rename(final)
            finally:
                staging.unlink(missing_ok=True)
        if args.chat_assets:
            with mapped_shards(library, layout, plan, streams, spans) as arena:
                rows = partial(token_logits, run, arena, layout, plan["config"]["vocab_size"],
                               CONFIG["expert_count"])
                if serve:
                    import uvicorn
                    from version.v8.scripts.intellect3_loopback_v8 import make_app

                    uvicorn.run(make_app(chat, args.capacity, rows), host="127.0.0.1",
                                port=args.loopback_port, workers=1, proxy_headers=False)
                for index, request in enumerate(prepared):
                    answer = generate_request(chat, request, args.capacity, args.max_new_tokens, rows)
                    print(json.dumps({"request": index, "publisher_revision": REVISION,
                                      **answer}), flush=True)
        if args.token_id:
            if args.direct_map:
                with mapped_shards(library, layout, plan, streams, spans) as arena, ExitStack() as output_stack:
                    output = output_stack.enter_context(args.logits_out.open("xb")) if args.logits_out else None
                    run_and_record(run, arena, layout, plan["config"]["vocab_size"],
                                   args.token_id, args.greedy_steps, output)
            else:
                # Release the ctypes view before closing the Python mmap.
                with final.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapped:
                    arena = (ctypes.c_uint8 * len(mapped)).from_buffer(mapped)
                    try:
                        output = stack.enter_context(args.logits_out.open("xb")) if args.logits_out else None
                        run_and_record(run, arena, layout, plan["config"]["vocab_size"],
                                       args.token_id, args.greedy_steps, output)
                    finally:
                        del arena


if __name__ == "__main__":
    main()
