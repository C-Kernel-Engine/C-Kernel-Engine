"""Compare all same-token CPU decode logits against a local llama.cpp build."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def compare(actual, expected):
    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError("nonfinite or different vocabulary")
    a, b = actual.astype(float), expected.astype(float)
    if not np.linalg.norm(a) or not np.linalg.norm(b):
        raise ValueError("zero logits")
    return dict(
        top=int(a.argmax()),
        reference_top=int(b.argmax()),
        max_abs=float(np.max(np.abs(a - b))),
        relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
        cosine=float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)),
    )


def main():
    parser = argparse.ArgumentParser()
    for name in ["llama", "gguf", "run", "report"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--text", default="The capital of France is")
    parser.add_argument("--flash", choices=["auto", "disabled"], default="auto")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from ck_chat import CKModel

    model = CKModel(args.run)
    if not model.load(gguf_path=str(args.gguf)):
        raise RuntimeError("load failed")
    ids = model.encode(args.text)
    if not 1 <= len(ids) <= 512:
        raise ValueError("expected 1..512 tokens")
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "oracle"
        raw = Path(d) / "logits.bin"
        libs = args.llama.resolve() / "build/bin"
        subprocess.run(
            [
                "cc",
                str(Path(__file__).with_name("gguf_oracle.c")),
                "-I",
                args.llama / "include",
                "-I",
                args.llama / "ggml/include",
                "-L",
                libs,
                "-lllama",
                "-lggml",
                "-lggml-base",
                f"-Wl,-rpath,{libs}",
                "-o",
                exe,
            ],
            check=True,
        )
        subprocess.run([exe, args.gguf, raw, args.flash, *map(str, ids)], check=True)
        ref = np.fromfile(raw, np.float32).reshape(len(ids), -1)
    rows = [compare(model.decode_step(token), r) for token, r in zip(ids, ref)]
    report = dict(
        flash=args.flash, model=args.gguf.name, ids=ids, vocab=ref.shape[1], rows=rows
    )
    report["decode_agreement"] = all(
        r["top"] == r["reference_top"] and r["cosine"] >= 0.999 for r in rows
    )
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report)
    if not report["decode_agreement"]:
        raise SystemExit("decode agreement failed")


if __name__ == "__main__":
    main()
