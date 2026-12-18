"""Package the checked image reader stages and their planned buffers for ck-host-v8."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


from .unlimited_ocr_reader_v8 import Reader, rotation_tables, export_checked_ir

ROOT = Path(__file__).resolve().parents[3]


def byte_pieces(tokenizer_file, count):
    """Invert ByteLevel's byte alphabet before joining tokens, including split UTF-8."""
    config = json.loads(tokenizer_file.read_text())
    if config["decoder"]["type"] != "ByteLevel":
        raise ValueError("expected ByteLevel decoder")
    visible = [i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174]
    alphabet = {chr(i): i for i in visible}
    alphabet.update({chr(256+j): i for j, i in enumerate(i for i in range(256) if i not in visible)})
    pieces = [None] * count
    for text, index in config["model"]["vocab"].items():
        pieces[index] = bytes(alphabet[c] for c in text) if all(c in alphabet for c in text) else text.encode()
    for entry in config["added_tokens"]:
        if entry["id"] < count:
            pieces[entry["id"]] = b"" if entry["special"] else entry["content"].encode()
    # Padded vocabulary rows are invalid predictions.
    return [None if item is None else item.hex() for item in pieces]


def export(reader, checkpoint, work, output, budget, border, task, ir):
    stages = {}
    for name in ("sam", "clip", "bridge", "prefill", "step"):
        stage = getattr(reader, name)
        folder = work / name
        layout = json.loads((folder/"layout.json").read_text())["memory"]
        weights = layout["weights"]["entries"]
        if name == "step":
            if weights != shared:
                raise ValueError("step and prefill weight layouts differ")
        else:
            if name == "prefill":
                shared = weights
            with (output/f"{name}.arena").open("xb") as f:
                f.truncate(max(len(stage.arena), len(reader.step.arena)) if name == "prefill" else len(stage.arena))
                for item in weights:
                    start = item["abs_offset"]
                    f.seek(start)
                    f.write(memoryview(stage.arena).cast("B")[start:start+item["size"]])
        identity = stage.library.ck_checked_bundle_build_identity
        identity.restype = ctypes.c_char_p
        stages[name] = dict(entry=stage.fn.__name__, identity=identity().decode(),
                            size=len(stage.arena), buffers={b["name"]: [b["abs_offset"], b["size"]]
                                                          for b in layout["activations"]["buffers"]})
        shutil.copyfile(folder/"generated.so", output/f"{name}.so")
        if ir:
            export_checked_ir(folder, output/name)
    with (output/"rotation.bin").open("xb") as f:
        for table in rotation_tables(reader.rows, budget):
            table.tofile(f)
    reader.embedding.tofile(output/"embedding.bin")
    pieces = byte_pieces(checkpoint/"tokenizer.json", len(reader.embedding))
    (output/"pieces.json").write_text(json.dumps(pieces))
    manifest = dict(version=1, task=task, stages=stages, size=reader.image_size, border=border,
                    budget=budget, window=reader.window, prompt=reader.prompt_ids, rows=reader.rows,
                    vocab=len(reader.embedding))
    (output/"reader.json").write_text(json.dumps(manifest, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--task", choices=["ocr", "document", "svg"], required=True)
    ap.add_argument("--image-size", type=int, choices=[1024, 2048])
    ap.add_argument("--vertical-border", type=int, choices=[0, 128], default=0)
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--ir", action="store_true")
    args = ap.parse_args()
    svg = args.task == "svg"
    size = args.image_size or (2048 if svg else 1024)
    if not svg and size != 1024:
        ap.error("OCR and document packages require 1024 inputs")
    budget = args.max_tokens if args.max_tokens is not None else dict(svg=2048, ocr=160, document=1024)[args.task]
    if args.output.exists() or (svg and args.vertical_border) or not 1 <= budget <= 8192:
        ap.error("choose a new directory, a budget of 1–8192 and no SVG border")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        output = work/"package"
        output.mkdir()
        reader = Reader(args.checkpoint, work, svg=svg, budget=budget, image_size=size,
                        document_parsing=args.task == "document")
        export(reader, args.checkpoint, work, output, budget, args.vertical_border, args.task, args.ir)
        subprocess.run(["make", "ck-reader-v8"], cwd=ROOT, check=True)
        shutil.copyfile(ROOT/"build/reader.so", output/"reader.so")
        with (output/"SHA256SUMS").open("x") as sums:
            for path in sorted(output.rglob("*")):
                if path.is_file() and path.name != "SHA256SUMS":
                    with path.open("rb") as f:
                        print(hashlib.file_digest(f, "sha256").hexdigest(), "  ", path.relative_to(output), sep="", file=sums)
        output.rename(args.output)


if __name__ == "__main__":
    main()
