#!/usr/bin/env python3
"""Replay isolated Inkling text, vision and draft projections with ranged publisher weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from version.v8.scripts.build_inkling2_mini_projection_circuit import (  # noqa: E402
    BASE_REVISION, SOURCE_REVISION, TRANSFORMERS_REVISION, attention_projections, controller_gates,
    draft_projections, vision_patch, vision_merger,
)
from version.v8.scripts.checked_circuit_authoring_v8 import declared_f32_weight_shapes  # noqa: E402
from version.v8.scripts.compile_checked_bundle_v8 import compile_declared_f32_graph  # noqa: E402

from version.v8.scripts.audit_inkling2_mini_v8 import BASE_ID, MODEL_ID

REVISIONS = {MODEL_ID: SOURCE_REVISION, BASE_ID: BASE_REVISION}
SHARD = "model-00001-of-00001.safetensors"
HEADER_HASH = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2"
PAYLOAD_BYTES = 19_525_870_752
MTP_SIZE = 635_795_744
MTP_HEADER = "753b21c80ea24bce28d63e40a64e49fc27b4a9c59b855837b99e563868dc4bc1"
MTP_URL = f"https://huggingface.co/{MODEL_ID}/resolve/{SOURCE_REVISION}/mtp.safetensors?download=true"
SHARD_URL = f"https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/{SOURCE_REVISION}/{SHARD}?download=true"


def digest(content):
    return hashlib.sha256(content).hexdigest()


def _range(url, first, last, total, name):
    req = Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urlopen(req, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{total}":
            raise ValueError(f"publisher did not honor the pinned tensor range: {name}")
        payload = response.read(last - first + 2)
    if len(payload) != last - first + 1:
        raise ValueError(f"short tensor response: {name}")
    return payload


def read_bf16(header, name, shape, *, model=MODEL_ID, draft=False):
    if draft and model != MODEL_ID:
        raise ValueError("Inkling Mini Base has no publisher draft")
    size = MTP_SIZE if draft else PAYLOAD_BYTES
    url = MTP_URL if draft else f"https://huggingface.co/{model}/resolve/{REVISIONS[model]}/{SHARD}?download=true"
    info = json.loads(header)[name]
    start, end = info["data_offsets"]
    data_bytes = 2 * math.prod(shape)
    if (info["dtype"] != "BF16" or info["shape"] != shape
            or not 0 <= start < end <= size or end - start != data_bytes
            or data_bytes > 32 * 1024 * 1024):
        raise ValueError(f"unexpected projection tensor: {name}")
    base = 8 + len(header)
    first, last = base + start, base + end - 1
    payload = _range(url, first, last, base + size, name)
    weights = (np.frombuffer(payload, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if not np.isfinite(weights).all():
        raise ValueError(f"nonfinite weights: {name}")
    return weights, {"raw_bf16_sha256": digest(payload), "bytes": data_bytes,
                     "source_shape": shape, "shard_byte_range_inclusive": [first, last]}


def replay(folder, graph, weights, rng, torch):
    fn, arena, view, _ = compile_declared_f32_graph(folder, graph, weights)
    ops = graph["block_types"]["block"]["body"]["ops"]
    expected = {}
    for op in ops:
        source = op["graph_slots"]["inputs"]["input"]
        key = source.removeprefix("external:")
        if source.startswith("external:") and key not in expected:
            raw = rng.standard_normal(view(key).shape, dtype=np.float32) * np.float32(0.2)
            # Fixed synthetic operands use the same BF16-representable input on both paths.
            expected[key] = torch.from_numpy(raw).bfloat16().float()
            view(key)[:] = expected[key].numpy()
        if "weight_refs" in op:
            weight = torch.from_numpy(weights[op["weight_refs"]["weight"]])
            bias = op["weight_refs"].get("bias")
            expected[op["id"]] = torch.nn.functional.linear(
                expected[key], weight, torch.from_numpy(weights[bias]) if bias else None)
        elif op["op"] == "gelu":
            expected[op["id"]] = torch.nn.functional.gelu(expected[key])
        else:
            expected[op["id"]] = torch.tanh(expected[key])

    if fn(arena, len(arena)):
        raise RuntimeError("native projection entry failed")
    errors = {}
    for op in ops:
        name = op["id"]
        got, want = view(name), expected[name].numpy()
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=3e-5, err_msg=name)
        diff = got.astype("f8") - want.astype("f8")
        errors[name] = {"max_abs": float(abs(diff).max()), "rmse": float(np.sqrt(np.mean(diff * diff)))}
    identity = json.loads((folder / "build-identity.json").read_text())
    return {"tokens": graph["contract"]["runtime_invariants"]["tokens"], "checkpoints": errors,
            "loaded_build_identity_sha256": identity["build_identity_sha256"],
            "library_sha256": digest((folder / "generated.so").read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path,
                        help="safetensors-header.json from the pinned metadata audit")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--model", choices=REVISIONS, default=MODEL_ID)
    parser.add_argument("--draft", action="store_true", help="only replay Mini's separate MTP projections")
    args = parser.parse_args()
    if args.draft and args.model != MODEL_ID:
        parser.error("Inkling Mini Base has no publisher draft")
    revision = REVISIONS[args.model]
    if args.draft:
        header = _range(MTP_URL, 8, 5671, 5672 + MTP_SIZE, "draft header")
        if digest(header) != MTP_HEADER:
            parser.error("unexpected MTP header")
    else:
        if not args.header:
            parser.error("--header is required for the main checkpoint")
        header = args.header.read_bytes()
        if digest(header) != HEADER_HASH:
            parser.error("safetensors header differs from the pinned audit")
    args.output.mkdir(mode=0o700)

    import torch
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    report = {"status": "RUNNING", "checkpoint_revision": revision, "model": args.model,
              "transformers_source_revision": TRANSFORMERS_REVISION,
              "header_sha256": digest(header), "shard": "mtp.safetensors" if args.draft else SHARD,
              "scope": "real BF16 weights expanded to FP32; synthetic BF16-representable inputs; FP32 projection and activation oracle",
              "seed": 414, "oracle": f"PyTorch {torch.__version__} FP32 eager",
              "weights": {}, "results": {}}
    target = args.output / "report.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    rng = np.random.default_rng(report["seed"])
    try:
        builders = (draft_projections,) if args.draft else (
            vision_patch, vision_merger, attention_projections, controller_gates)
        for builder in builders:
            graph = builder()
            weights = {}
            for name, shape in declared_f32_weight_shapes(graph).items():
                weights[name], report["weights"][name] = read_bf16(header, name, shape, model=args.model, draft=args.draft)
            for tokens in (1, 8):
                folder = args.output / f"{builder.__name__}-{tokens}"
                folder.mkdir()
                circuit = builder(tokens=tokens)
                circuit["contract"]["provenance"]["checkpoint_revision"] = revision
                report["results"][folder.name] = replay(folder, circuit, weights, rng, torch)
        report["status"] = "PASS_COMPONENT_REPLAY"
    except Exception as error:
        report.update(status="FAIL", error=str(error))
        raise
    finally:
        target.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
