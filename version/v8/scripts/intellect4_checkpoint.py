"""Bind the split IQ2_XS GGUF directly to a checked single-token circuit (Linux)."""

from contextlib import ExitStack
import argparse
import hashlib
import json
import mmap
import os
import subprocess
import tempfile
from pathlib import Path
from math import prod, isfinite
import sys
from version.v8.scripts.intellect4_history import record
from array import array
from version.v8.scripts.intellect4_native import decoder, gguf as gg, V, RATIOS
from version.v8.scripts.intellect4_precision import packed_layouts, ROLES
from version.v8.scripts.intellect4_decode import rotary_frequencies
from version.v8.scripts.true_bpe_v8 import intellect4_tokenizer
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph


def inventory(stack, folder, tokenizer):
    if sys.byteorder != "little":
        raise ValueError("requires a little-endian host")
    tensors = {}
    files = []
    end = 0
    tok = intellect4_tokenizer(str(tokenizer))
    for s in range(3):
        p = folder / f"INTELLECT-4-IQ2_XS-{s + 1:05d}-of-00003.gguf"
        f = stack.enter_context(p.open("rb"))
        size = os.fstat(f.fileno()).st_size
        if f.read(8) != b"GGUF\x03\0\0\0":
            raise ValueError("expected GGUF v3")
        reader = gg.GGUFReader(f)
        n = reader.u64()
        m, ts, d = gg.read_gguf_directory(reader, reader.u64(), n, None)
        if (
            m["split.no"] != s
            or m["split.count"] != 3
            or m["split.tensors.count"] != 1328
            or n != len(ts)
        ):
            raise ValueError("invalid shard manifest")
        gg.validate_gguf_payload(ts, d, 32, size, require_known_sizes=True)
        if not s:
            if (
                m["general.architecture"] != "deepseek4"
                or tuple(m["deepseek4.attention.compress_ratios"]) != RATIOS
            ):
                raise ValueError("unexpected architecture")
            required = {
                "block_count": 43,
                "embedding_length": 4096,
                "attention.head_count": 64,
                "attention.head_count_kv": 1,
                "attention.sliding_window": 128,
                "attention.indexer.top_k": 512,
                "expert_count": 256,
                "expert_used_count": 6,
                "expert_weights_scale": 1.5,
                "expert_weights_norm": True,
                "hash_layer_count": 3,
                "expert_shared_count": 1,
                "hyper_connection.count": 4,
                "hyper_connection.sinkhorn_iterations": 20,
                "rope.freq_base": 10000,
                "attention.compress_rope_freq_base": 160000,
                "rope.scaling.factor": 16,
                "swiglu_clamp_exp": [10.0] * 43,
                "swiglu_clamp_shexp": [10.0] * 43,
            }
            for key, expected in required.items():
                if m.get("deepseek4." + key) != expected:
                    raise ValueError("unexpected " + key)
            if tok._vocab != {k: i for i, k in enumerate(m["tokenizer.ggml.tokens"])} or m[
                "tokenizer.ggml.merges"
            ] != [" ".join(z) for z in json.loads(tokenizer.read_text())["model"]["merges"]]:
                raise ValueError("tokenizer mismatch")
        files.append((f.fileno(), end, size))
        for k, t in ts.items():
            if k in tensors:
                raise ValueError("duplicate " + k)
            tensors[k] = (f.fileno(), end, d + t.offset, t)
        end = (end + size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
    if len(tensors) != 1328:
        raise ValueError("incomplete GGUF")
    return tok, tensors, files, end


def bind(schema, tensors, start, params):
    used = set()

    def locate(key, shape, kind):
        fd, base, offset, t = tensors[key]
        if tuple(t.dims) != tuple(shape[::-1] + [1] * (4 - len(shape))) or t.ggml_type != kind:
            raise ValueError(f"{key}: {t.dims}/{t.ggml_type} expected {shape}/{kind}")
        used.add(key)
        return fd, base, offset

    def read(key, shape, kind=0):
        fd, _, offset = locate(key, shape, kind)
        size = (2 if kind == 30 else 4) * prod(shape)
        raw = os.pread(fd, size, offset)
        if len(raw) != size:
            raise ValueError("short parameter read: " + key)
        if kind == 30:
            # BF16 occupies the high half of each little-endian FP32 word.
            expanded = bytearray(size * 2)
            expanded[2::4] = raw[::2]
            expanded[3::4] = raw[1::2]
            return expanded
        return raw

    def attention(i):
        r = RATIOS[i]

        def get(name, *shape):
            return read(f"blk.{i}.{name}.weight", list(shape))

        parts = [
            array("f", rotary_frequencies(r)).tobytes(),
            get("attn_sinks", 64),
            get("attn_kv_a_norm", 512),
        ]
        if r:
            parts.append(get("attn_compressor_norm", 512))
            ape = get("attn_compressor_ape", r, 1024 if r == 4 else 512)
            if r == 4:
                parts.append(get("indexer_compressor_norm", 128))
                idx = get("indexer_compressor_ape", 4, 256)
                # Four positions, two overlapping banks per position.
                ape = b"".join(
                    ape[j * 2048 : (j + 1) * 2048] + idx[j * 512 : (j + 1) * 512] for j in range(8)
                )
            parts.append(ape)
        return b"".join(parts)

    banks = {}
    for i, formats in enumerate(dict(packed_layouts())["IQ2_XS"]):
        for role, fmt in zip(ROLES, formats):
            shared = role.startswith("shared")
            suffix = role.removeprefix("shared_") + ("_shexp" if shared else "_exps")
            dims = [2048, 4096] if not role.endswith("down") else [4096, 2048]
            banks[f"blk.{i}.ffn_{suffix}.weight"] = (dims if shared else [256, *dims], fmt.upper())
    entries = []
    for key, (shape, dtype) in schema.items():
        data = None
        if key.endswith("_params"):
            data = attention(int(key[1:-7]))
        elif key.endswith("ffn_gate_inp.weight"):
            data = read(key, shape, 30)
        if data is not None:
            if len(data) != prod(shape) * 4 or not all(map(isfinite, memoryview(data).cast("f"))):
                raise ValueError(key)
            params.seek((params.tell() + 63) // 64 * 64)
            address = start + params.tell()
            size = params.write(data)
        else:
            dims, fmt = banks.get(key, (shape, dtype))
            kind = {"F32": 0, "I32": 26}.get(fmt)
            if kind is None:
                kind = getattr(gg, "GGML_TYPE_" + fmt)
            size = (
                4 * prod(dims)
                if kind in (0, 26)
                else prod(dims[:-1]) * gg.ggml_row_bytes(kind, dims[-1])
            )
            if dtype == "I8" and size != prod(shape):
                raise ValueError(key)
            group = 0
            name = key
            if ".attn_output_a.weight." in key:
                name, g = key.rsplit(".", 1)
                group = int(g)
                dims = [8192, 4096]
            _, base, offset = locate(name, dims, kind)
            address = base + offset + group * size
        entries.append(dict(name=key, shape=shape, dtype=dtype, size=size, file_offset=address))
    if tensors.keys() != used:
        raise ValueError(f"unused tensors {tensors.keys() - used}")
    return entries


def build(folder, graph, config, entries, files, tokens, steps):
    circuit = folder / "circuit.json"
    circuit.write_text(json.dumps(graph))
    source = dict(config=config, entries=entries, template=graph, quant_summary={})
    # This is a bounded one-row graph. Position and cache state are explicit inputs.
    layout, *_ = compile_native_graph(folder, source, circuit)
    memory = layout["memory"]
    expected = {e["name"]: (e["file_offset"], e["size"]) for e in entries}
    actual = {e["name"]: (e["abs_offset"], e["size"]) for e in memory["weights"]["entries"]}
    if actual != expected or memory["arena"]["activations_base"] < max(b + s for _, b, s in files):
        raise ValueError("compiler layout disagrees with checkpoint")
    buffers = {b["name"]: b for b in memory["activations"]["buffers"]}

    def offset(k):
        return buffers[k]["abs_offset"]

    def rows(items):
        return ",".join("{" + ",".join(str(int(x)) for x in row) + "}" for row in items)

    caches = []
    for i in range(len(RATIOS)):
        state = f"l{i}_cache"
        candidate = f"l{i}_candidate"
        caches.append((offset(state), offset(candidate), buffers[state]["size"]))
    header = folder / "request.h"
    header.write_text(
        f"""
static const size_t arena_size={memory["arena"]["total_size"]};
static const size_t writable={memory["arena"]["activations_base"] // mmap.PAGESIZE * mmap.PAGESIZE};
static const int steps={steps}, vocab={V};
static const int32_t prompt[]={rows([tokens])};
static const struct {{int fd; size_t start,bytes;}} files[]={{ {rows(files)} }};
static const struct {{size_t state,candidate,bytes;}} cache[]={{ {rows(caches)} }};
"""
        + "".join(
            f"static const size_t {k}_offset={offset(k)};\n"
            for k in ("tokens", "position", "lookup", "logits")
        )
    )
    host = Path(__file__).resolve().parents[3] / "benchmarks/intellect4_native.c"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I.",
            str(host),
            "-L.",
            "-l:generated.so",
            "-Wl,-rpath,$ORIGIN",
            "-o",
            "run",
        ],
        cwd=folder,
        check=True,
    )


def execute(folder, files, tokens, steps, args):
    reference = None
    if args.verify:
        reference = json.loads(
            (
                Path(__file__).resolve().parents[1] / "test_assets/intellect4/iq2_xs_replay.json"
            ).read_text()
        )
        if (
            tokens != reference["tokens"][: len(tokens)]
            or steps > len(reference["sha256"])
            or (len(tokens) < len(reference["tokens"]) and steps != len(tokens))
        ):
            raise ValueError("verification needs the reference prompt or a teacher-forced prefix")
    context = dict(
        profile="IQ2_XS",
        machine=os.uname().machine,
        cpu=next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        ),
        shards=[(size, os.fstat(fd).st_mtime_ns) for fd, _, size in files[:-1]],
        threads=os.environ.get("CK_NUM_THREADS", "auto"),
        affinity=sorted(os.sched_getaffinity(0)),
        prompt_sha256=hashlib.sha256(array("i", tokens)).hexdigest(),
        binary=json.loads((folder / "build-identity.json").read_text())["library_sha256"],
        host=hashlib.sha256((folder / "run").read_bytes()).hexdigest(),
        prompt_length=len(tokens),
    )
    with args.output.open("xb") as out:
        result = subprocess.run(
            [folder / "run"],
            pass_fds=[fd for fd, _, _ in files],
            stdout=out,
            stderr=subprocess.PIPE,
            text=True,
        )
    print(result.stderr, file=sys.stderr, end="")
    samples = []
    status = "failed"
    try:
        result.check_returncode()
        if args.output.stat().st_size != steps * V * 4:
            raise ValueError("incorrect logit payload length")
        with args.output.open("rb") as logits:
            for line in result.stderr.splitlines():
                if not line.startswith("step "):
                    continue
                _, i, token, best, wall, cpu, blocks, rss = line.split()
                row = array("f")
                row.fromfile(logits, V)
                expected_token = tokens[int(i)] if int(i) < len(tokens) else samples[-1]["prediction"]
                if (
                    int(i) != len(samples)
                    or int(token) != expected_token
                    or not all(map(isfinite, row))
                    or int(best) != row.index(max(row))
                ):
                    raise ValueError("invalid native result")
                samples.append(
                    dict(
                        seconds=float(wall),
                        cpu=float(cpu),
                        read_blocks=int(blocks),
                        rss_kib=int(rss),
                        prediction=int(best),
                        sha256=hashlib.sha256(row).hexdigest(),
                    )
                )
        if len(samples) != steps:
            raise ValueError("incomplete timing")
        status = "unchecked"
        if reference:
            status = "mismatch"
            for i, s in enumerate(samples):
                if (
                    s["sha256"] != reference["sha256"][i]
                    or s["prediction"] != reference["predictions"][i]
                ):
                    raise ValueError(f"logit parity failed at step {i}")
            status = "matched"
        print(status, steps, "steps", sum(s["seconds"] for s in samples), "seconds")
        return [s["prediction"] for s in samples[len(tokens) - 1 :]]
    finally:
        if args.ledger:
            record(args.ledger, context, samples, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", default="<｜begin▁of▁sentence｜>The capital of France is")
    parser.add_argument("--generate", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Compare every requested FP32 logit hash with the checked replay",
    )
    parser.add_argument("--ledger", type=Path)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Fresh processes per build, subsequent files get .2, .3, ...",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("positive repetitions required")
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        tok, tensors, files, end = inventory(stack, args.model_dir, args.tokenizer)
        tokens = tok.encode(args.prompt).ids
        steps = len(tokens) + args.generate - 1
        if not tokens or args.generate < 1 or steps > 4096:
            raise ValueError("expected 1..4096 steps")
        graph, config, schema = decoder(steps)
        params = stack.enter_context(tempfile.TemporaryFile())
        entries = bind(schema, tensors, end, params)
        params.flush()
        files.append((params.fileno(), end, params.tell()))
        build(folder, graph, config, entries, files, tokens, steps)
        output = args.output
        for trial in range(args.repetitions):
            if trial:
                args.output = output.with_name(output.name + f".{trial + 1}")
            print(tok.decode(execute(folder, files, tokens, steps, args)), flush=True)


if __name__ == "__main__":
    main()
