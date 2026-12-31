"""Build a standalone audio executable from a checked tensor circuit.

Only the compiler sees JSON. The executable accepts the checkpoint and WAV or streaming PCM.
The optional diagnostic path receives concatenated FP32 outputs.
"""

import argparse
import math
import os
import struct
import sys
import zipfile
import re
import subprocess
from pathlib import Path

from version.v8.dsl_compiler.tensor_blocks import expand, select_variant
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.strict_json_v8 import load_unique_json

V8 = Path(__file__).resolve().parents[1]
ROOT = V8.parents[1]


def stream_bindings(doc, buffers, slots, registry):
    """Resolve declared session state and fixed language tables to arena offsets."""
    config = doc["stream"]
    decoder = next(
        (m for m in registry["kernels"] if m["id"] == config["pcm_kernel"]), None
    )
    if not decoder or decoder["variant"] != "signed_16_interleaved_channel_mean_fp32":
        raise ValueError("invalid PCM provider")
    inputs = doc["inputs"]
    size = inputs[doc["frontend"]["pcm"]]
    hop, reflect, tail, flush = (config[k] for k in ("hop", "reflect", "tail", "flush"))
    if (
        not slots
        or any(type(x) is not int for x in (hop, reflect, tail, flush))
        or not 0 < hop <= size
        or not 0 < reflect <= size // 2
        or not 0 <= flush <= tail <= 2**24
    ):
        raise ValueError("invalid stream window")
    step, lang, ids = (
        config[k] for k in ("step_input", "language_input", "piece_input")
    )
    if (
        len({step, lang, ids, doc["frontend"]["pcm"]}) != 4
        or inputs.get(step) != 1
        or inputs.get(lang) != 1
        or not 0 < inputs.get(ids, 0) <= 65536
    ):
        raise ValueError("invalid stream controls")
    lines = [
        "#define CK_STREAM 1",
        "#define CK_PCM " + decoder["impl"]["function"],
        f"#define HOP {hop}",
        f"#define REFLECT {reflect}",
        f"#define PADDING {tail + flush}",
        f"#define STEPS_OFFSET {buffers[step]['abs_offset']}",
        f"#define LANGUAGE_OFFSET {buffers[lang]['abs_offset']}",
        f"#define IDS_OFFSET {buffers[ids]['abs_offset']}",
        "static const struct {size_t dst, src, bytes;} updates[] = {",
    ]
    for key, source in slots.items():
        dst, src = buffers[key], buffers[source]
        start = src["abs_offset"] + src["size"] - dst["size"]
        if src["size"] < dst["size"] or src["dtype"] != dst["dtype"]:
            raise ValueError("invalid state extent")
        lines.append("    {%d,%d,%d}," % (dst["abs_offset"], start, dst["size"]))
    lines += [
        "};",
        "static const struct {const char *code; float index; float ids[%d];} languages[] = {"
        % inputs[ids],
    ]
    if not config["languages"]:
        raise ValueError("empty language inventory")
    for code, spec in config["languages"].items():
        index = spec["index"]
        if (
            not re.fullmatch("[a-zA-Z0-9_-]+", code)
            or type(index) is not int
            or not 0 <= index < 65536
        ):
            raise ValueError("invalid language")
        values = []
        for lo, hi in spec["ranges"]:
            if (
                not 0 <= lo < hi <= doc["frontend"]["vocabulary_size"]
                or len(values) + hi - lo > inputs[ids]
            ):
                raise ValueError("invalid piece range")
            values.extend(range(lo, hi))
        if len(values) != inputs[ids] or values[0] != doc["frontend"]["blank"]:
            raise ValueError("invalid vocabulary selection")
        lines.append('    {"%s",%d,{%s}},' % (code, index, ",".join(map(str, values))))
    return lines + ["};"], decoder["impl"]["sources"]


def resolve_window_resampler(front, registry):
    """The radius-bearing worker ABI requires one validated sinc provider."""
    candidates = [
        m["impl"] for m in registry["kernels"]
        if m["op"] == "audio_resample"
        and m["variant"] == "rational_coordinate_hann_windowed_sinc_fp64_accum_fp32_output"
        and any(cap["contract_id"] == front.get("resample_contract")
                and cap["status"] == "validated" and "prefill" in cap["phases"]
                and cap["function"] == m["impl"]["function"]
                for cap in m.get("numerical_capabilities", []))
    ]
    if len(candidates) != 1:
        raise ValueError("expected one compatible window resampler")
    return candidates[0]


def compile_audio(folder, doc, *, worker=False):
    front = doc["frontend"]
    pcm, tokens = front["pcm"], front["tokens"]
    vocab, blank = front["vocabulary_size"], front["blank"]
    rate = front["sample_rate"]
    required = {pcm}
    if "stream" in doc:
        required.update(
            doc["stream"][k] for k in ("step_input", "language_input", "piece_input")
        )
    if (
        front["archive"] != "tzf3"
        or set(doc["inputs"]) != required
        or tokens not in doc["outputs"]
        or type(vocab) is not int
        or not 0 < vocab <= 65536
        or type(blank) is not int
        or not 0 <= blank < vocab
        or type(rate) is not int
        or not 0 < rate <= 384000
    ):
        raise ValueError("invalid audio frontend")
    registry = load_unique_json(V8 / "kernel_maps/KERNEL_REGISTRY.json")
    provider = next(
        (m for m in registry["kernels"] if m["id"] == front["audio_kernel"]), None
    )
    if (
        not provider
        or provider["op"] != "audio_wav_decode"
        or provider["variant"] != "riff_wave_pcm16_window_parse_channel_mean_fp32"
    ):
        raise ValueError("expected a registered PCM16 window decoder")
    parser = next((m for m in registry["kernels"] if m["id"] == front.get("wav_parser")), None)
    if not parser or parser["op"] != "wav_parse" or parser["variant"] != "audio_wav_parse_memory":
        raise ValueError("expected a registered WAV memory parser")
    if worker:
        resampler = resolve_window_resampler(front, registry)
    slots = {}
    graph, names, declarations = expand(
        doc, state_slots=slots if "stream" in doc else None
    )
    entry = graph["native_entry"]["function"]
    digest = doc["archive_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid checkpoint digest")
    for key, n in doc["zero_weights"].items():
        if (
            key not in names
            or doc["tensor_storage"][key] != ["fp32", n]
            or type(n) is not int
            or not 0 < n <= 65536
        ):
            raise ValueError("invalid zero initializer")
    folder.mkdir(parents=True, exist_ok=True)
    layout = compile_checked_weight_graph(
        folder,
        graph,
        None,
        declarations,
        plan_only=True,
        emit_object=True,
        preserve_activations=[*doc["inputs"], *doc["outputs"], *slots, *slots.values()],
    )
    memory = layout["memory"]
    buffers = {b["name"]: b for b in memory["activations"]["buffers"]}
    weights = {b["name"]: b for b in memory["weights"]["entries"]}
    if any(buffers[k]["dtype"] != "fp32" for k in [pcm, *doc["outputs"]]):
        raise ValueError("expected floating point audio buffers")
    constants = {
        "ARENA_BYTES": memory["arena"]["total_size"],
        "PCM_OFFSET": buffers[pcm]["abs_offset"],
        "SAMPLES": doc["inputs"][pcm],
        "RATE": rate,
        "TOKEN_OFFSET": buffers[tokens]["abs_offset"],
        "TOKEN_COUNT": buffers[tokens]["size"] // 4,
        "VOCAB": vocab,
        "BLANK": blank,
    }
    # Emit data bindings only. Both called functions are resolved by the compiler
    # or the kernel registry. No checkpoint bytes are needed during compilation.
    lines = [
        f"extern int {entry}(uint8_t *, size_t);",
        f"#define CK_ENTRY {entry}",
        "#define CK_PARSE_WAV " + parser["impl"]["function"],
        "#define CK_DECODE " + provider["impl"]["function"],
        *(f"#define {key} {value}u" for key, value in constants.items()),
        "static const uint8_t expected_sha256[] = {"
        + ",".join(map(str, bytes.fromhex(digest)))
        + "};",
        "static const struct ck_tzf_binding bindings[] = {",
    ]
    for key, ident in sorted(names.items()):
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,1024}", key):
            raise ValueError("invalid checkpoint name")
        w = weights[ident]
        kind = {"F32": "CK_TZF_FLOAT", "I8": "CK_TZF_CODES"}[w["dtype"]]
        if key in doc.get("int8_rows", []):
            if w["dtype"] != "I8":
                raise ValueError("invalid row storage")
            kind = "CK_TZF_I8"
        if key in doc["zero_weights"]:
            kind = "CK_TZF_ZERO"
        lines.append(
            '    {"%s", %d, %d, %s},' % (key, w["abs_offset"], w["size"], kind)
        )
    lines += ["};", "static const struct {size_t offset, bytes;} outputs[] = {"]
    for key in doc["outputs"]:
        b = buffers[key]
        lines.append("    {%d, %d}," % (b["abs_offset"], b["size"]))
    lines.append("};")
    sources = set(provider["impl"]["sources"]) | set(parser["impl"]["sources"])
    if "stream" in doc:
        extra, impl = stream_bindings(doc, buffers, slots, registry)
        lines.extend(extra)
        sources.update(impl)
    if worker:
        frame_ms = doc["contract"]["serving"]["frame_ms"]
        numerator = doc["stream"]["hop"] * 1000
        frames, rem = divmod(numerator, rate * frame_ms)
        if rem or not frames or constants["TOKEN_COUNT"] % frames:
            raise ValueError("inconsistent frame and token geometry")
        lines += ["#define CK_RESAMPLE " + resampler["function"],
                  f"#define FRAME_MS {frame_ms}",
                  f"#define SYMBOLS_PER_FRAME {constants['TOKEN_COUNT'] // frames}"]
    (folder / "audio_bindings.h").write_text("\n".join(lines) + "\n")
    if worker:
        if "stream" not in doc:
            raise ValueError("window worker requires a streaming circuit")
        sources.update(resampler["sources"])
    exe = folder / ("window.o" if worker else "audio-request")
    subprocess.run(
        [
            "cc",
            "-r", "-nostdlib", "-std=c11",
            *(["-DCK_WINDOW_WORKER"] if worker else []),
            "-O2",
            "-ffunction-sections",
            "-fdata-sections",
            "-ffp-contract=off",
            "-I",
            ROOT / "include",
            "-I",
            folder,
            V8 / "src/ck_audio_window_main.c",
            V8 / "src/ck_tzf3.c",
            *(ROOT / src for src in sorted(sources)),
            folder / "generated.o",
            "-o",
            folder / "window.o",
        ],
        check=True,
    )
    if worker:
        return exe
    subprocess.run(["make", "--no-print-directory", "link-window-request-v8"], cwd=ROOT,
                   env={**os.environ, "CK_WINDOW_BUILD": str(folder.resolve())}, check=True,
                   stdout=subprocess.DEVNULL)
    return exe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("circuit", type=Path)
    p.add_argument("archive", nargs="?", type=Path)
    p.add_argument("wav", nargs="?", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument(
        "--stream", action="store_true", help="build the stateful PCM stream variant"
    )
    p.add_argument(
        "--int8",
        action="store_true",
        help="use the declared INT8 activation variant with --stream",
    )
    args = p.parse_args()
    if args.int8 and not args.stream:
        p.error("--int8 requires --stream")
    if (args.archive is None) != (args.wav is None):
        p.error("supply both an archive and a WAV for immediate replay")
    doc = load_unique_json(args.circuit)
    if args.stream:
        if args.archive is not None:
            p.error(
                "build with CIRCUIT FOLDER --stream and invoke audio-request directly"
            )
        doc = select_variant(doc, "stream")
        if args.int8:
            doc = select_variant(doc, "int8")
    exe = compile_audio(args.folder.resolve(), doc)
    if args.archive is not None:
        raw = args.folder / "outputs.f32"
        subprocess.run([exe, args.archive, args.wav, str(args.offset), raw], check=True)
        shapes = load_unique_json(args.folder / "circuit.json")["activation_buffers"]
        export_outputs(raw, args.folder / "outputs.npz", shapes, doc["outputs"])


def export_outputs(raw, target, shapes, names):
    """Write uncompressed NPY 1.0 entries directly from native FP32 output."""
    dtype = "<f4" if sys.byteorder == "little" else ">f4"
    with raw.open("rb") as src, zipfile.ZipFile(target, "w") as archive:
        for name in names:
            shape = tuple(shapes[name]["shape"])
            size = 4 * math.prod(shape)
            data = src.read(size)
            if len(data) != size:
                raise ValueError("short generated tensor output")
            header = repr(dict(descr=dtype, fortran_order=False, shape=shape)).encode("ascii")
            header += b" " * (-(11 + len(header)) % 64) + b"\n"
            archive.writestr(name + ".npy", b"\x93NUMPY\x01\x00" +
                             struct.pack("<H", len(header)) + header + data)
        if src.read(1):
            raise ValueError("unexpected trailing tensor data")


if __name__ == "__main__":
    main()
