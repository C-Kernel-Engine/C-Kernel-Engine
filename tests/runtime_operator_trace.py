"""Opt-in CPU operator traces for a single isolated prefill replay."""
from contextlib import contextmanager
import argparse
import gzip
from pathlib import Path
import hashlib
import http.client
import json
import math
import re
import uuid

import numpy as np


def valid_shape(shape):
    # Kineto represents TensorList arguments (e.g. aten::cat) as nested shapes.
    return isinstance(shape, list) and (
        all(type(d) is int and d >= 0 for d in shape) or all(valid_shape(d) for d in shape))


def summarize(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        events = json.load(stream)["traceEvents"]
    totals = {}
    skipped = 0
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "cpu_op":
            continue
        duration = event.get("dur")
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError("invalid operator duration")
        attrs = event.get("args", {})
        shapes = attrs.get("Input Dims")
        if not shapes:
            skipped += 1
            continue
        if not isinstance(shapes, list) or any(
                not valid_shape(shape)
                for shape in shapes):
            raise ValueError("invalid operator shapes")
        if not any(shapes):
            skipped += 1
            continue
        name = event["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("missing operator name")
        types = attrs.get("Input type")
        key = (name, json.dumps(shapes), json.dumps(types))
        row = totals.setdefault(key, dict(op=name, input_shapes=shapes, input_types=types,
                                          calls=0, inclusive_cpu_us=0.0))
        row["calls"] += 1
        row["inclusive_cpu_us"] += duration
    if not totals:
        raise ValueError(f"no shaped CPU operations in {path}, enable record_shapes")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(trace=str(path), sha256=digest, skipped_unshaped=skipped,
                operators=sorted(totals.values(), key=lambda x: -x["inclusive_cpu_us"]))


def control(args, action, body):
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    try:
        client.request("POST", "/" + action + "_profile", json.dumps(body),
                       {"Content-Type": "application/json"})
        result = client.getresponse()
        result.read()
        if result.status != 200:
            raise ValueError(f"{action}_profile HTTP {result.status}")
    finally:
        client.close()


@contextmanager
def recording(args, prefix):
    if args.runtime == "pytorch":
        import torch
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    record_shapes=True) as profile:
            yield
        profile.export_chrome_trace(str(args.trace_dir / (prefix + ".trace.json")))
    else:
        body = dict(profile_prefix=prefix)
        if args.runtime in ("sglang", "ktransformers"):
            body.update(output_dir=str(args.trace_dir.resolve()), record_shapes=True,
                        activities=["CPU"])
        control(args, "start", body)
        try:
            yield
        finally:
            control(args, "stop", {})


def capture_trace(args, run, ids, expected):
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    prefix = "cke" + uuid.uuid4().hex
    with recording(args, prefix):
        actual = run(ids)
    if not np.array_equal(actual, expected):
        raise ValueError("profiling changed the reference output")
    paths = sorted(p for p in args.trace_dir.rglob(f"*{prefix}*")
                   if p.name.endswith((".trace.json", ".trace.json.gz")) and p.is_file())
    if not paths:
        raise ValueError(f"missing fresh trace for {prefix} under {args.trace_dir}")
    return [summarize(p) for p in paths]


def capture_geometry(policy, length):
    if length < 1:
        raise ValueError("missing prompt")
    if policy == "batched":
        return 0, length
    if policy == "sequential_decode":
        return length - 1, 1
    raise ValueError(f"unmapped capture policy {policy}")


def read_boundary(folder, policy, length, layer, key, width):
    token, rows = capture_geometry(policy, length)
    base = f"tok_{token:04d}_layer_{layer:03d}_"
    path = folder / (base + key + ".f32")
    if key.endswith("_last"):
        if path.exists():
            rows = 1
        else:
            path = folder / (base + key.removesuffix("_last") + ".f32")
    if width <= 0 or path.stat().st_size != rows * width * 4:
        raise ValueError(f"unexpected shape for {path.name}")
    values = np.fromfile(path, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite decoder boundary {path.name}")
    return values[-width:]


def compare_captures(left, right, policy, length, layers, width, required):
    if left.samefile(right) or layers < 1:
        raise ValueError("expected two separate captures and a positive layer count")
    last, _ = capture_geometry(policy, length)
    names = {p.name for p in left.glob("*.f32")}
    other = {p.name for p in right.glob("*.f32")}
    if not names or names != other:
        raise ValueError(f"missing or unmatched exports: {sorted(names ^ other)[:5]}")
    if any(not re.fullmatch(r"[A-Za-z0-9_]+", key) for key in required):
        raise ValueError("invalid required export")
    for token in range(last + 1):
        for layer in range(layers):
            for key in ("layer_input", "layer_out", *required):
                name = f"tok_{token:04d}_layer_{layer:03d}_{key}.f32"
                if name not in names:
                    raise ValueError(f"missing expected export {name}")
                if key in ("layer_input", "layer_out"):
                    read_boundary(left, policy, token + 1 if last else length, layer, key, width)
    signatures = {}
    for name in sorted(names):
        coordinate = re.fullmatch(r"tok_(\d+)_layer_(-?\d+)_.+\.f32", name)
        if (not coordinate or int(coordinate[1]) > last or
                not -1 <= int(coordinate[2]) < layers):
            raise ValueError(f"unexpected capture coordinate {name}")
        for path in (left / name, right / name):
            if not path.stat().st_size or path.stat().st_size % 4:
                raise ValueError(f"invalid byte count at {path}")
        a, b = (np.fromfile(folder / name, dtype=np.float32) for folder in (left, right))
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"shape or finite check failed at {name}")
        mismatch = np.flatnonzero(a.view(np.uint32) != b.view(np.uint32))
        if mismatch.size:
            raise ValueError(f"nonrepeatable capture {name} at element {mismatch[0]}")
        signatures[name] = hashlib.sha256(a.tobytes()).hexdigest()
    return dict(scope="captured_fp32_repeatability", policy=policy, tokens=length, layers=layers,
                exports=len(names), required=required, hashes=signatures)


def layer_drift(model, run, ids, expected, folder, budget, probes=(), policy="batched"):
    """Compare the last prompt token at every decoder block boundary."""
    from xray_decoder_pytorch_v8 import decoder_layers
    layers = decoder_layers(model)
    captures = {}
    handles = []

    mapping = {}
    for spec in probes:
        key, _, module = spec.partition("=")
        if (not re.fullmatch(r"[a-zA-Z0-9_]+", key) or not module or
                key in {"layer_input", "layer_out_last"} or key in mapping):
            raise ValueError(f"invalid or duplicate probe {spec}")
        mapping[key] = module

    def observe(index, output):
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if index in captures or tensor.ndim != 3 or tuple(tensor.shape[:2]) != (1, len(ids)):
            raise ValueError(f"ambiguous decoder boundary {index}")
        captures[index] = tensor[0, -1].detach().float().cpu().numpy().copy()

    try:
        handles.append(layers[0].register_forward_pre_hook(lambda _, inputs: observe((0, "layer_input"), inputs)))
        for i, layer in enumerate(layers):
            for key, module in mapping.items():
                handles.append(layer.get_submodule(module).register_forward_hook(
                    lambda _, inputs, out, k=key, i=i: observe((i, k), out)))
            handles.append(layer.register_forward_hook(
                lambda _, inputs, out, i=i: observe((i, "layer_out_last"), out)))
        if not np.array_equal(run(ids), expected):
            raise ValueError("decoder hooks changed the reference logits")
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    if len(captures) != 1 + len(layers) * (1 + len(mapping)):
        raise ValueError("missing decoder hook output")
    for (i, key), reference in captures.items():
        values = read_boundary(folder, policy, len(ids), i, key, reference.size)
        delta = values.astype(np.float64) - reference
        if not np.isfinite(delta).all():
            raise ValueError(f"nonfinite reference at layer {i} {key}")
        worst = int(np.argmax(abs(delta)))
        rows.append(dict(layer=i, checkpoint=key, module=mapping.get(key), width=reference.size, max_abs=float(abs(delta[worst])),
                         worst_channel=worst, rmse=float(np.sqrt(np.mean(delta ** 2)))))
    return dict(boundaries=rows, first_over_budget=next((r for r in rows if r["max_abs"] > budget), None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check two isolated CK_DEBUG_EXPORT_HIDDEN directories")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--policy", required=True, choices=["batched", "sequential_decode"])
    for flag in ("tokens", "layers", "width"):
        parser.add_argument("--" + flag, type=int, required=True)
    parser.add_argument("--require", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"status": "fail"}
    try:
        report.update(compare_captures(args.left, args.right, args.policy, args.tokens,
                                       args.layers, args.width, args.require))
        report["status"] = "pass"
    except (OSError, ValueError) as error:
        report["error"] = str(error)
        print(error)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(int(report["status"] != "pass"))
