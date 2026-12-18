"""Provisioned validation for the native CLI, reset-per-line REPL and greedy MTP."""

import argparse
import ctypes
import json
import mmap
from pathlib import Path
import subprocess
import tempfile
from version.v8.scripts.nemochonk_nano_v8 import decoder
from tests.wide_decoder_reference import compare


def run(folder, tokens, prompt):
    def invoke(*args, stdin=None):
        return subprocess.run(
            ["./nano", "--tokens", str(tokens), *args],
            cwd=folder,
            input=stdin,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout

    text = invoke(prompt)
    if not text.strip() or invoke(stdin=(prompt + "\n/exit\n").encode()) != text:
        raise ValueError("CLI/REPL mismatch")
    baseline = json.loads(invoke("--harness", prompt))
    mtp = [
        json.loads(line)
        for line in invoke("--mtp", "--harness", stdin=((prompt + "\n") * 2).encode()).splitlines()
    ]
    if len(mtp) != 2 or mtp[0] != mtp[1] or baseline["tokens"] != mtp[0]["tokens"] or not mtp[0]["proposed"]:
        raise ValueError("draft verification or reset mismatch")
    images = []
    for pixel in (b"\x00\x00\x00", b"\xff\x00\x00"):
        with tempfile.NamedTemporaryFile() as image:
            image.write(pixel * (28 * 28))
            image.flush()
            images.append(json.loads(invoke("--rgb", image.name, "--harness", prompt)))
    if any(x["prompt_tokens"] != baseline["prompt_tokens"] + 2 for x in images):
        raise ValueError("image framing mismatch")
    return dict(text=text.decode(errors="replace"), baseline=baseline, mtp=mtp[0], images=images)


def replay(folder):
    previous = None
    for name in ("base", "draft"):
        root = folder / name
        seq = decoder(draft=name == "draft")
        seq.finish()
        memory = json.loads((root / "layout.json").read_text())["memory"]
        offsets = {b["name"]: b["abs_offset"] for b in memory["activations"]["buffers"]}
        lib = ctypes.CDLL(str((root / "generated.so").resolve()))
        fn = getattr(lib, seq.graph.circuit["native_entry"]["function"])
        with (root / "arena.bin").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as arena:
            if previous is not None:
                arena[offsets["previous"] : offsets["previous"] + len(previous)] = previous
            ctypes.c_int32.from_buffer(arena, offsets["token"]).value = 1 if name == "base" else 3
            if fn(
                ctypes.c_void_p(ctypes.addressof(ctypes.c_uint8.from_buffer(arena))),
                ctypes.c_size_t(len(arena)),
            ):
                raise ValueError(name)
            h = offsets[seq.values["hidden"]]
            previous = arena[h : h + 4 * seq.d["width"]]
            propagated = compare(seq, memory, arena, propagate=True)
            (root / "propagated.json").write_text(json.dumps(propagated,indent=2,allow_nan=False))
            print(name, "propagated", propagated[seq.values["predictions"]],flush=True)
            report = compare(seq, memory, arena)
            (root / "same-input.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(name, len(report), max((x["max_abs"], k) for k, x in report.items()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, default=2)
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.replay:
        replay(args.folder)
    else:
        print(json.dumps(run(args.folder, args.tokens, args.prompt)))
