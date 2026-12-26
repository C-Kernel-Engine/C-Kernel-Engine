"""Compare a single generated prefill with teacher-forced resident P/D schedules.

P counts prompt IDs. D counts evaluated response IDs, never just sampled IDs.
Each schedule consumes the identical prefix of the input file. No HTTP or sampling.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from certify_sequence_checkpoint_v8 import load_sequence_model, declared_state_regions, sha_file, signature


def plan(spec, total, minimum, alignment, group, *, resident_suffix=False):
    """Keep request boundaries. Use only new IDs to reach a legal append split."""
    if min(total, alignment, group) < 1 or minimum < 0:
        raise ValueError("invalid geometry")
    step = math.lcm(alignment, group)
    pos = 0
    spans = []
    for item in spec.split(","):
        if not re.fullmatch("[PD][1-9][0-9]*", item):
            raise ValueError("expected comma-separated spans such as P1024,D64,P256")
        end = pos + int(item[1:])
        if end > total:
            raise ValueError("schedule exceeds input")
        if item[0] == "P" and pos:
            aligned = ((max(pos, minimum) + step - 1) // step) * step
            cut = min(aligned, end)
            if end - cut == 1 and (resident_suffix or end - pos == 1):
                cut = end
            if cut > pos:
                spans.append(("bridge", pos, cut))
                pos = cut
        if pos < end:
            kind = "decode" if item[0] == "D" else "prompt"
            spans.append((kind, pos, end))
        pos = end
    if len(spec.split(",")) < 2:
        raise ValueError("supply at least two segments for a composition check")
    if pos != total:
        raise ValueError("schedule does not consume exactly the requested IDs")
    return spans


def execute(model, ids, spans, suffix=None):
    model.ck_model_kv_cache_reset()
    if model.ck_model_get_active_tokens() != 0:
        raise RuntimeError("reset did not return to zero")
    records = []
    for kind, start, end in spans:
        if model.ck_model_get_active_tokens() != start:
            raise RuntimeError("invalid resident position")
        t0 = time.perf_counter()
        if kind == "prompt":
            tokens = (C.c_int32 * (end - start))(*ids[start:end])
            embed = suffix if start and suffix is not None else model.ck_model_embed_tokens
            if embed(tokens, len(tokens)) != 0:
                raise RuntimeError(f"failed prefill at {start}")
        else:
            for i in range(start, end):
                if model.ck_model_decode(ids[i], None) or model.ck_model_get_active_tokens() != i + 1:
                    raise RuntimeError(f"failed decode at {i}")
        if model.ck_model_get_active_tokens() != end:
            raise RuntimeError(f"wrong committed position at {end}")
        records.append(dict(kind=kind, start=start, end=end, seconds=time.perf_counter()-t0))
        print(records[-1], flush=True)
    return records


def run(args, report):
    bundle = args.bundle.resolve()
    layout = json.loads((bundle / "layout_decode.json").read_text())
    capacity = layout["config"]["context_length"]
    ids = json.loads(args.ids.read_text())
    if not isinstance(ids, list) or not 1 <= args.tokens <= min(capacity, len(ids)):
        raise ValueError("requested length exceeds available IDs or compiled context")
    ids = ids[:args.tokens]
    required = declared_state_regions(layout)
    if os.environ.get("CK_V8_FORCE_DECODE_PREFILL", "0") != "0":
        raise ValueError("forced decode prefill would invalidate cold comparison")
    model, report["loaded_libraries"] = load_sequence_model(bundle)
    engine = bundle / "libckernel_engine.so"
    model.ck_model_free.restype = model.ck_model_kv_cache_reset.restype = None
    geometry = (model.ck_model_prefill_append_min_prefix(),
                model.ck_model_prefill_append_alignment(), model.ck_model_prefill_append_row_group())
    if geometry[0] < 1 or geometry[1] < 2:
        raise ValueError("no certified multi-token continuation contract")
    suffix = getattr(model, "ck_model_embed_resident_suffix", None)
    phase = getattr(model, "ck_model_resident_append_alignment", None)
    if (phase is None) != (suffix is None):
        raise ValueError("incomplete resident suffix ABI")
    report["ordinary_alignment"] = geometry[1]
    if suffix is not None:
        alignment = phase()
        if (alignment <= 0 or geometry[1] % alignment or geometry[2] <= 0
                or alignment % geometry[2]):
            raise ValueError("incompatible resident suffix geometry")
        geometry = (geometry[0], alignment, geometry[2])
    schedules = [("cold", [("prompt", 0, len(ids))])]
    schedules.extend((spec, plan(spec, len(ids), *geometry, resident_suffix=suffix is not None))
                     for spec in args.schedule)
    report.update(bundle=str(bundle), tokens=len(ids), capacity=capacity, geometry=geometry,
                  ids_sha256=hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                  engine_sha256=sha_file(engine), layout_sha256=sha_file(bundle / "layout_decode.json"),
                  model_sha256=sha_file(bundle / "libmodel.so"), regions=required, cases=[])
    if model.ck_model_init(str(bundle / "weights.bump").encode()):
        raise RuntimeError("model initialization failed")
    try:
        vocab = model.ck_model_get_vocab_size()
        if vocab <= 0 or any(type(i) is not int or not 0 <= i < vocab for i in ids):
            raise ValueError("invalid token ID or vocabulary")
        reference = None
        for spec, spans in schedules:
            records = execute(model, ids, spans, suffix)
            logits = (C.c_float * vocab)()
            if model.ck_model_forward(logits):
                raise RuntimeError("forward failed")
            sig = signature(model, logits, required)
            if reference is None:
                reference, expected = sig, logits
            report["cases"].append(dict(schedule=spec, spans=records, signature=sig,
                exact=sig == reference, max_abs_logit=max(abs(a-b) for a,b in zip(logits, expected)),
                top1=max(range(vocab), key=logits.__getitem__),
                different_regions=[k for k in required if sig["state"][k] != reference["state"][k]]))
            args.out.write_text(json.dumps(report, indent=2)+"\n")
        report["verdict"] = "PASS" if all(c["exact"] for c in report["cases"]) else "DIFFERENT"
    finally:
        model.ck_model_free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "ids", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--schedule", action="append", required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.ids.resolve():
        parser.error("use separate IDs and report paths")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema": "cke.resident_composition.v1", "verdict": "INCOMPLETE"}
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2)+"\n")
    print(report["verdict"], flush=True)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
