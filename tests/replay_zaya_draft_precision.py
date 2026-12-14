"""Pack the separate ZAYA diffusion output matrix and replay captured hidden states.

libggml-base is used only for reference quantization and independent decoding.
"""

import argparse
import ctypes as C
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from tests.test_v8_zaya_packed_drafts import compile_projection
from tests.test_v8_zaya_single_forward import compile_mtp
from version.v8.scripts.packed_draft_projection_v8 import TYPES, ggml_row_bytes


def pack_reference(library, projection, precision):
    lib = C.CDLL(str(library.resolve()))
    suffix = precision.replace("Q", "q")
    pack = getattr(lib, "quantize_row_" + suffix + "_ref")
    unpack = getattr(lib, "dequantize_row_" + suffix)
    for fn in (pack, unpack):
        fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
        fn.restype = None
    rows, width = projection.shape
    if projection.dtype != torch.bfloat16 or projection.device.type != "cpu" or width % 256:
        raise ValueError("expected block-aligned BF16 draft projection")
    stride = ggml_row_bytes(TYPES[precision], width)
    packed = np.empty((rows, stride), np.uint8)
    dense = torch.empty((rows, width), dtype=torch.float32)
    for i in range(0, rows, 2048):
        src = projection[i : i + 2048].float().contiguous()
        if not torch.isfinite(src).all():
            raise ValueError("nonfinite source projection")
        pack(src.data_ptr(), packed[i].ctypes.data, src.numel())
        unpack(packed[i].ctypes.data, dense[i].data_ptr(), src.numel())
    return packed.ravel(), dense


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ggml", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=TYPES, nargs="+", default=list(TYPES))
    args = parser.parse_args()
    torch.set_num_threads(6)
    heads = load_file(args.checkpoint / "draft-heads.safetensors")
    projection = heads["diffusion_output_layer.weight"]
    mtp = compile_mtp(
        args.output / "mtp",
        torch,
        heads["diffusion_markov_head.w1"],
        heads["diffusion_markov_head.w2"].T.contiguous(),
    )
    for precision in args.precision:
        packed, dense = pack_reference(args.ggml, projection, precision)
        project = compile_projection(args.output / precision, precision, packed, *projection.shape)
        reports = []
        for path in args.inputs:
            with np.load(path, allow_pickle=False) as capture:
                hidden = capture["hidden"]
                target = torch.from_numpy(capture["target"]).view(torch.bfloat16)
                drafts = capture["drafts"].tolist()
                expected = capture["proposals"].tolist()
                committed = capture["committed"].tolist()
            if hidden.shape != (16, projection.shape[1]) or hidden.dtype != np.uint16:
                raise ValueError("invalid hidden capture")
            start = perf_counter()
            wide, bits = project(hidden)
            elapsed = perf_counter() - start
            x = torch.from_numpy(hidden).view(torch.bfloat16)
            ref = torch.cat([x.double() @ w.double().T for w in dense.split(8192)], dim=1).float()
            actual = torch.from_numpy(wide)
            torch.testing.assert_close(actual, ref, atol=2e-4, rtol=2e-5)
            canvas = torch.from_numpy(bits).view(torch.bfloat16)
            if not torch.equal(canvas, actual.bfloat16()):
                raise ValueError("incorrect BF16 narrowing")
            tokens, proposals, _ = mtp(target, canvas, drafts)
            if tokens != committed:
                raise ValueError("draft precision changed target verification")
            report = dict(
                precision=precision,
                capture=str(path),
                weight_bytes=packed.nbytes,
                projection_seconds=elapsed,
                fp32_max_abs=float((actual - ref).abs().max()),
                matching_draft_ids=sum(a == b for a, b in zip(expected, proposals)),
                proposals=proposals,
                baseline=expected,
            )
            reports.append(report)
            print(json.dumps(report), flush=True)
        (args.output / precision / "results.json").write_text(json.dumps(reports, indent=2) + "\n")
        del project, packed, dense


if __name__ == "__main__":
    main()
