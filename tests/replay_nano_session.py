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
        memory = json.loads((root / "layout.json").read_text())["memory"]
        capacities = {json.loads(buf["shape"])[0] for buf in memory["activations"]["buffers"]
                      if buf["name"].endswith("_kv")}
        if len(capacities) != 1:
            raise ValueError("missing or inconsistent KV capacity")
        seq = decoder(draft=name == "draft", context=capacities.pop())
        seq.finish()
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


def replay_worker(folder):
    from contextlib import closing
    from server.checked_chat import Worker

    with closing(Worker(folder)) as worker:
        fixtures = {
            "Hello, 世界!": [21424, 1044, 229243, 1033],
            "a\r\nb\tπ = 12345": [1097, 1013, 1010, 1098, 1009, 3320, 1354, 1032, 1690, 20500],
            "👩🏽‍💻 café\n日本語": [84930, 1169, 138216, 1189, 2898, 97693, 1187, 37862, 1010, 238579],
            "[INST]🚀[/INST]": [1091, 213975, 1093, 9895, 1154, 1128, 40002, 213975, 1093],
        }
        for text, expected in fixtures.items():
            if worker.encode(text) != expected:
                raise ValueError("Tekken v15 token mismatch")
        ids = worker.encode("The capital of France is")
        first = list(worker.generate(ids, 1))
        extended = ids + [first[0][0]]
        warm = list(worker.generate(extended, 2))
        if worker.last_reused != len(ids):
            raise ValueError("missing exact-prefix reuse")
        cold = list(worker.generate(extended, 2))
        if worker.last_reused or cold != warm:
            raise ValueError("cache changed the answer")
        changed = [1, *extended]
        list(worker.generate(changed, 1))
        if worker.last_reused:
            raise ValueError("incorrect prefix reuse")
        print(json.dumps(dict(utf8_cases=len(fixtures), reused=len(ids), matching=len(warm),
                              context=worker.capacity)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, default=2)
    p.add_argument("--prompt", default="Hello")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if args.worker:
        replay_worker(args.folder)
    elif args.replay:
        replay(args.folder)
    else:
        print(json.dumps(run(args.folder, args.tokens, args.prompt)))
