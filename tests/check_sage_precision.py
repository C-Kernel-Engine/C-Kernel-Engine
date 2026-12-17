"""Compare generated candidate projections to independent ggml packed-weight replays."""

import argparse
import ctypes as C
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from tests.replay_sage_decision import publisher
from version.v8.decision.run_sage_decision import readout
from version.v8.scripts.packed_draft_projection_v8 import TYPES, ggml_row_bytes


def bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def replay(lib, kind, hidden, weights, markers, counts, temperature):
    width = hidden.shape[1]
    raw = (weights.astype(np.uint32) << 16).view(np.float32)
    packed = np.empty(len(weights) * ggml_row_bytes(TYPES[kind], width), np.uint8)
    expanded = np.empty_like(raw)
    name = kind.replace("Q", "q")
    for func, src, dst in (
        (f"quantize_row_{name}_ref", raw, packed),
        (f"dequantize_row_{name}", packed, expanded),
    ):
        fn = getattr(lib, func)
        fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
        fn.restype = None
        fn(src.ctypes.data, dst.ctypes.data, raw.size)
    reference = hidden[markers].astype(np.float64) @ expanded.astype(np.float64).T
    expected = (bf16(reference).astype(np.uint32) << 16).view(np.float32)
    with tempfile.TemporaryDirectory() as d:
        logits, prob = readout(
            Path(d),
            bf16(hidden),
            weights,
            markers,
            counts,
            temperature=temperature,
            packed=(kind, packed),
        )
    np.testing.assert_array_equal(logits, expected)
    return logits, prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ggml", type=Path, help="Pinned llama.cpp libggml-base.so")
    parser.add_argument("requests", type=Path, nargs="+")
    args = parser.parse_args()
    import torch

    lib = C.CDLL(str(args.ggml.resolve()))
    identity = hashlib.sha256(args.ggml.read_bytes()).hexdigest()
    api = publisher(args.checkpoint)
    b = api.DecisionEngine(checkpoint=args.checkpoint, device="cpu").backend
    with torch.inference_mode():
        for path in args.requests:
            row = api.validate_request(json.loads(path.read_text()))
            c, batch, pos = b.encode(row)
            counts = [len(c.symbols[k]) for k in c.fields]
            hidden = b.model.model(**batch, use_cache=False).last_hidden_state[0]
            codes = list(b.code_ids[: max(counts)])
            weights = b.model.lm_head.weight[codes].view(torch.uint16).numpy()
            ref = b.model.lm_head(hidden[pos])[:, codes].float().numpy()
            for kind in TYPES:
                logits, p = replay(
                    lib,
                    kind,
                    hidden.float().numpy(),
                    weights,
                    pos.tolist(),
                    counts,
                    api.DEFAULT_TEMPERATURE,
                )
                changed = 0
                for i, n in enumerate(counts):
                    base = ref[i, :n]
                    predicted = logits[i, :n].astype(np.float64)
                    raw = np.exp(predicted - predicted.max())
                    calibrated = api.scale_probabilities(
                        dict(enumerate(raw / raw.sum())), api.DEFAULT_TEMPERATURE
                    )
                    np.testing.assert_allclose(
                        p[i, :n], list(calibrated.values()), rtol=0, atol=1e-6
                    )
                    changed += int(base.argmax() != predicted.argmax())
                print(
                    json.dumps(
                        {
                            "request": str(path),
                            "ggml_sha256": identity,
                            "projection": kind,
                            "exact_packed_logits": True,
                            "top1_changes_vs_bf16": changed,
                            "max_logit_delta_vs_bf16": float(abs(ref - logits).max()),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
