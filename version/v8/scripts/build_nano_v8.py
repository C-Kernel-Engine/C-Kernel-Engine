"""Build native, bounded-context Nano bundles from the pinned local preview."""

import argparse, base64, hashlib, json, os, struct, subprocess
from pathlib import Path
from version.v8.scripts.checked_sequence_v8 import V8, compile_sequence, read
from version.v8.scripts.nemochonk_nano_v8 import decoder
from version.v8.scripts.validate_generated_entry_v8 import validate_entry, memory_html


def index(folder, spec):
    tensors = {}
    for name, digest in spec["artifacts"].items():
        path = folder / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"checkpoint checksum mismatch {name}")
        if name.endswith(".safetensors"):
            with path.open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                for key, t in json.loads(f.read(length)).items():
                    if key == "__metadata__":
                        continue
                    if key in tensors:
                        raise ValueError(key)
                    start, end = t["data_offsets"]
                    tensors[key] = (path, 8 + length + start, end - start, t["shape"], t["dtype"])
    return tensors


def pack(folder, seq, layout, tensors, reuse=None):
    from contextlib import ExitStack

    path = folder / "arena.partial"
    if reuse is not None:
        reuse = reuse.resolve(strict=True)
        if (folder / "arena.bin").exists() or reuse.stat().st_size < layout["arena"]["activations_base"]:
            raise ValueError("shared arena requires a fresh target and complete weights")
    with ExitStack() as stack:
        out = stack.enter_context(reuse.open("rb") if reuse else path.open("xb"))
        if not reuse:
            out.truncate(layout["arena"]["total_size"])
        handles = {}
        for i in layout["weights"]["entries"]:
            key = i["name"]
            pattern = seq.names[key]
            shape, dtype = seq.graph.weights[key]
            count = shape[0] if "*" in pattern else 1
            out.seek(i["abs_offset"])
            for j in range(count):
                n = pattern.replace("*", str(j))
                source, start, size, physical, storage = tensors[n]
                expected = shape
                if "*" in pattern and "bank_views" in seq.template:
                    axes = seq.template["bank_views"][pattern.split("*.", 1)[1]]
                    expected = [seq.d[axis] for axis in axes]
                elif "*" in pattern:
                    width, inner = seq.d["latent"], seq.d["mix_width"]
                    rows, cols = (inner, width) if ".w1." in n else (width, inner)
                    expected = [rows, cols // (32 if n.endswith("_scale") else 2)]
                if (
                    physical != expected
                    or size * count != i["size"]
                    or storage != ("U8" if dtype == "I8" else dtype)
                ):
                    raise ValueError(n)
                if source not in handles:
                    handles[source] = stack.enter_context(source.open("rb"))
                if reuse:
                    source_file = handles[source]
                    source_file.seek(start)
                    while size:
                        chunk = min(size, 8 << 20)
                        data = source_file.read(chunk)
                        if len(data) != chunk or out.read(chunk) != data:
                            raise ValueError(f"shared weight mismatch for {n}")
                        size -= chunk
                    continue
                while size:
                    copied = os.sendfile(out.fileno(), handles[source].fileno(), start, size)
                    if not copied:
                        raise EOFError(n)
                    size -= copied
                    start += copied
    if reuse:
        (folder / "arena.bin").symlink_to(reuse)
        stored = reuse.stat().st_size
        (folder / "shared-weights.json").write_text(json.dumps({
            "file_bytes": stored, "weights_end": layout["arena"]["activations_base"],
            "arena_bytes": layout["arena"]["total_size"],
        }))
        return stored
    path.replace(folder / "arena.bin")
    (folder / "shared-weights.json").unlink(missing_ok=True)
    return layout["arena"]["total_size"]


def emit(folder, seq, layout, stored_size=0, embedding_name="tok_embeddings.weight"):
    buffers = {i["name"]: i for i in layout["activations"]["buffers"]}

    def offset(key):
        return buffers[seq.values.get(key, key)]["abs_offset"]

    base = layout["arena"]["activations_base"]
    slots = []
    for a, b in seq.states.items():
        if buffers[a]["size"] != buffers[b]["size"] or offset(a) < base or offset(b) < base:
            raise ValueError(a)
        slots.append("{%d,%d,%d}" % (offset(a), offset(b), buffers[a]["size"]))
    embeddings = next(
        i["abs_offset"] for i in layout["weights"]["entries"] if i["name"] == embedding_name
    )
    entry = seq.graph.circuit["native_entry"]["function"]
    return f"""extern int {entry}(uint8_t *,size_t);
static const Transition {entry}_states[]={{{",".join(slots)}}};
static Model {folder.name}={{.run={entry},.stored_size={stored_size},.size={layout["arena"]["total_size"]},.start={base},
.embeddings={embeddings},.token={offset("token")},.position={offset("position")},.hidden={offset("hidden")},
.previous={offset("previous") if "previous" in buffers else 0},.logits={offset("predictions")},
.transitions={entry}_states,.count={len(slots)},.capacity={seq.d["context"]}}};
"""


def write_tokens(weights,dest):
    tok = read(weights / "tekken.json")
    with (dest / "tokens.bin").open("wb") as f:
        for t in tok["special_tokens"]:
            b=t["token_str"].encode()
            f.write(struct.pack("<I",len(b))+b)
        for t in tok["vocab"]:
            b = base64.b64decode(t["token_bytes"], validate=True)
            f.write(struct.pack("<I", len(b)) + b)


def build(weights, dest, context, reuse=None):
    if reuse is not None and dest.exists():
        raise ValueError("shared weights require a fresh destination")
    spec = read(V8 / "circuits/components/nemochonk_nano.json")
    tensors = index(weights, spec)
    objects = []
    header = "#define WIDTH 3072\n#define VOCAB 262144\n"
    for mode in ("base", "draft"):
        folder = dest / mode
        seq = decoder(context=context, draft=mode == "draft")
        layout, *_ = compile_sequence(folder, seq)
        report = validate_entry(seq.graph.circuit, folder)
        (folder / "verification.json").write_text(json.dumps(report, indent=2))
        (folder / "verification.html").write_text(memory_html(report))
        source = reuse / mode / "arena.bin" if reuse else None
        stored_size = pack(folder, seq, layout["memory"], tensors, source)
        header += emit(folder, seq, layout["memory"], stored_size)
        obj = folder / "entry.o"
        subprocess.run(
            [
                "objcopy",
                *(
                    ["--keep-global-symbol=argmax_f32", "--keep-global-symbol=speculative_verify_greedy_f32"]
                    if mode == "base"
                    else []
                ),
                "--keep-global-symbol=" + report["entry"],
                folder / "generated.o",
                obj,
            ],
            check=True,
        )
        objects.append(obj)
    from version.v8.scripts.nano_vision_v8 import build_image

    obj, vision = build_image(dest / "vision", tensors)
    objects.append(obj)
    header += vision
    (dest / "entries.h").write_text(header)
    write_tokens(weights,dest)
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-Wl,--gc-sections",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            dest,
            "-I",
            V8.parents[1] / "include",
            V8.parents[1] / "src/tokenizer/rank_bpe.c",
            V8.parents[1] / "src/runtime/checked_text_session.c",
            *objects,
            "-lm",
            "-o",
            dest / "ck-chat",
        ],
        check=True,
    )
    # Keep the original CLI name for existing replay scripts.
    alias = dest / "nano"
    if not alias.is_symlink() or alias.readlink() != Path("ck-chat"):
        if alias.exists() or alias.is_symlink():
            alias.unlink()
        alias.symlink_to("ck-chat")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("weights", type=Path)
    a.add_argument("destination", type=Path)
    a.add_argument("--context", type=int, default=2048)
    a.add_argument("--reuse-weights", type=Path,
                   help="verify and link existing base/draft arenas into a fresh local bundle")
    args = a.parse_args()
    build(args.weights, args.destination, args.context, args.reuse_weights)
