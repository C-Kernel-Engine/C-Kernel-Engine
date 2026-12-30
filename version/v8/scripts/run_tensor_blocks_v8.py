"""Build a standalone audio executable from a checked tensor circuit.

Only the compiler sees JSON. The executable accepts the checkpoint, WAV,
optional sample offset and optional concatenated FP32 output path.
"""

import argparse
import re
import subprocess
from pathlib import Path

from version.v8.dsl_compiler.tensor_blocks import expand
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.strict_json_v8 import load_unique_json

V8 = Path(__file__).resolve().parents[1]
ROOT = V8.parents[1]


def compile_audio(folder, doc):
    front = doc["frontend"]
    pcm, tokens = front["pcm"], front["tokens"]
    vocab, blank = front["vocabulary_size"], front["blank"]
    rate = front["sample_rate"]
    if (front["archive"] != "tzf3" or set(doc["inputs"]) != {pcm}
            or tokens not in doc["outputs"] or type(vocab) is not int
            or not 0 < vocab <= 65536 or type(blank) is not int
            or not 0 <= blank < vocab or type(rate) is not int
            or not 0 < rate <= 384000):
        raise ValueError("invalid audio frontend")
    registry = load_unique_json(V8 / "kernel_maps/KERNEL_REGISTRY.json")
    provider = next((m for m in registry["kernels"] if m["id"] == front["audio_kernel"]), None)
    if (not provider or provider["op"] != "audio_wav_decode"
            or provider["variant"] != "riff_wave_pcm16_window_parse_channel_mean_fp32"):
        raise ValueError("expected a registered PCM16 window decoder")
    graph, names, declarations = expand(doc)
    entry = graph["native_entry"]["function"]
    digest = doc["archive_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid checkpoint digest")
    for key, n in doc["zero_weights"].items():
        if (key not in names or doc["tensor_storage"][key] != ["fp32", n]
                or type(n) is not int or not 0 < n <= 65536):
            raise ValueError("invalid zero initializer")
    folder.mkdir(parents=True, exist_ok=True)
    layout = compile_checked_weight_graph(
        folder, graph, None, declarations, plan_only=True, emit_object=True,
        preserve_activations=[pcm, *doc["outputs"]],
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
        "#define CK_DECODE " + provider["impl"]["function"],
        *(f"#define {key} {value}u" for key, value in constants.items()),
        "static const uint8_t expected_sha256[] = {" +
        ",".join(map(str, bytes.fromhex(digest))) + "};",
        "static const struct ck_tzf_binding bindings[] = {",
    ]
    for key, ident in sorted(names.items()):
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,1024}", key):
            raise ValueError("invalid checkpoint name")
        w = weights[ident]
        kind = {"F32": "CK_TZF_FLOAT", "I8": "CK_TZF_CODES"}[w["dtype"]]
        if key in doc["zero_weights"]:
            kind = "CK_TZF_ZERO"
        lines.append('    {"%s", %d, %d, %s},' % (key, w["abs_offset"], w["size"], kind))
    lines += ["};", "static const struct {size_t offset, bytes;} outputs[] = {"]
    for key in doc["outputs"]:
        b = buffers[key]
        lines.append('    {%d, %d},' % (b["abs_offset"], b["size"]))
    lines.append("};")
    (folder / "audio_bindings.h").write_text("\n".join(lines) + "\n")
    exe = folder / "audio-request"
    subprocess.run([
        "cc", "-std=c11", "-O2", "-ffunction-sections", "-fdata-sections",
        "-ffp-contract=off", "-I", ROOT / "include", "-I", folder,
        V8 / "src/ck_audio_window_main.c", V8 / "src/ck_tzf3.c",
        *(ROOT / src for src in provider["impl"]["sources"]),
        folder / "generated.o", "-Wl,--gc-sections", "-lm", "-lcrypto", "-o", exe,
    ], check=True)
    return exe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("circuit", type=Path)
    p.add_argument("archive", nargs="?", type=Path)
    p.add_argument("wav", nargs="?", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()
    if (args.archive is None) != (args.wav is None):
        p.error("supply both an archive and a WAV for immediate replay")
    doc = load_unique_json(args.circuit)
    exe = compile_audio(args.folder.resolve(), doc)
    if args.archive is not None:
        # Compatibility for callers consuming the optional NumPy diagnostics.
        import numpy as np

        raw = args.folder / "outputs.f32"
        subprocess.run([exe, args.archive, args.wav, str(args.offset), raw], check=True)
        shapes = load_unique_json(args.folder / "circuit.json")["activation_buffers"]
        with raw.open("rb") as f:
            outputs = {}
            for key in doc["outputs"]:
                shape = shapes[key]["shape"]
                outputs[key] = np.fromfile(f, np.float32, count=int(np.prod(shape))).reshape(shape)
        np.savez(args.folder / "outputs.npz", **outputs)


if __name__ == "__main__":
    main()
