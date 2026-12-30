"""X-Ray intervention on checked FP32 graphs via the registered affine U8 Q/DQ map."""
import hashlib
import sys
from pathlib import Path
import math

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
from version.v8.scripts import deit_tiny_v8 as model
from version.v8.scripts.xray_activation_intervention_v8 import intervene


def load_weights(path, declarations):
    from safetensors.numpy import load

    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != model.SHA256:
        raise ValueError("expected timm/deit_tiny_patch16_224.fb_in1k at 80e9686")
    tensors = load(data)
    for i in range(12):
        for suffix in ("weight", "bias"):
            prefix = f"blocks.{i}.attn."
            fused = tensors.pop(prefix + "qkv." + suffix)
            for part, block in zip("qkv", np.split(fused, 3)):
                tensors[prefix + part + "." + suffix] = block
    # Spatial windows flatten RGB in HWC order. The checkpoint uses OIHW.
    name = "patch_embed.proj.weight"
    tensors[name] = tensors[name].transpose(0, 2, 3, 1).reshape(192, -1)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensors["rgb.weight"] = np.diag(1 / (255 * std))
    tensors["rgb.bias"] = -mean / std
    for key, (shape, _) in declarations.items():
        value = tensors[key]
        if len(shape) == 4:
            a, b, k, d = shape
            value = value.reshape(a, b, d, k).transpose(0, 1, 3, 2)
        tensors[key] = np.ascontiguousarray(value.reshape(shape))
    return tensors


def calibrate(samples):
    """Freeze per-tensor min/max including zero using calibration activations only."""
    bounds = {}
    for sample in samples:
        if bounds and sample.keys() != bounds.keys():
            raise ValueError("inconsistent calibration sites")
        for name, values in sample.items():
            if values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"invalid FP32 calibration values at {name}")
            lo, hi = bounds.get(name, (0., 0.))
            bounds[name] = min(lo, float(values.min())), max(hi, float(values.max()))
    if not bounds:
        raise ValueError("empty calibration")
    result = {}
    for name, (lo, hi) in bounds.items():
        scale = float(np.float32((hi - lo) / 255))
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"invalid scale at {name}")
        result[name] = scale, round(-lo / scale)
    return result


def mse(reference, candidate):
    if (reference.shape != candidate.shape or not reference.size or
            not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise ValueError("expected aligned, finite observations")
    return float(np.mean((reference.astype(np.float64) - candidate) ** 2))


def paired(reference, baseline, trial, labels):
    """Paired image bootstrap. Labels are full classifier indices, never a subset argmax."""
    error = mse(reference, trial)
    mse(reference, baseline)
    if (trial.ndim != 2 or labels.shape != (len(trial),) or labels.dtype.kind not in 'iu'
            or labels.min() < 0 or labels.max() >= trial.shape[1]):
        raise ValueError("invalid classification labels")
    predictions = trial.argmax(1)
    correct = predictions == labels
    delta = correct.astype(int) - (baseline.argmax(1) == labels)
    rng = np.random.default_rng(42)
    samples = np.concatenate([rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)])
    return dict(n=len(labels), correct=int(correct.sum()), logit_mse=error,
                top1_matches=int((predictions == reference.argmax(1)).sum()),
                fixed=int((delta > 0).sum()), lost=int((delta < 0).sum()),
                delta_pp=float(delta.mean()*100),
                paired_95_pp=np.percentile(samples * 100, [2.5, 97.5]).tolist())


def sweep(graph, sites, candidates, execute, labels, split):
    """execute(graph, indices, observe) returns logits and optional copied activation dictionaries."""
    a, b = split
    if not 0 < a < b < len(labels) or not candidates or not set(candidates) <= set(sites):
        raise ValueError("expected separate calibration, ranking and evaluation samples")
    _, samples = execute(graph, range(a), sites)
    scales = calibrate(samples)
    if set(scales) != set(sites):
        raise ValueError("calibration coverage mismatch")
    del samples
    probe = range(a, b)
    ref, before = execute(graph, probe, candidates)
    quant, after = execute(intervene(graph, scales), probe, candidates)
    if len(before) != len(probe) or len(after) != len(probe):
        raise ValueError("missing activation samples")
    ranking = {}
    for site in candidates:
        restored, _ = execute(intervene(graph, scales, [site]), probe, ())
        ranking[site] = dict(activation_mse=float(np.mean([
            mse(x[site], y[site]) for x, y in zip(before, after)])),
            restored_logit_mse=mse(ref, restored))
    largest = max(candidates, key=lambda s: ranking[s]["activation_mse"])
    best = min(candidates, key=lambda s: ranking[s]["restored_logit_mse"])
    test = range(b, len(labels))
    fp, _ = execute(graph, test, ())
    base, _ = execute(intervene(graph, scales), test, ())
    outputs = {"fp32": fp, "qdq": base}
    for key, restored in [("largest_local", [largest]), ("best_logits", [best]), ("group", candidates)]:
        outputs[key], _ = execute(intervene(graph, scales, restored), test, ())
    return dict(schema="cke.xray.activation_qdq.v1", scales=scales, ranking=ranking,
                split=[a, b], probe_baseline_mse=mse(ref, quant), largest_local=largest,
                best_logits=best, held_out={k: paired(fp, base, v, labels[b:])
                                           for k, v in outputs.items()}), outputs


def main():
    import argparse
    import json
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path, help="Prepared Imagenette NPZ")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "version/v8/scripts"))
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    with np.load(args.dataset, allow_pickle=False) as data:
        images, labels = data["images"], data["labels"]
    if images.dtype != np.uint8 or images.shape != (len(labels), 224, 224, 3):
        raise ValueError("expected aligned RGB8 images")
    if len({hashlib.sha256(x.tobytes()).digest() for x in images}) != len(images):
        raise ValueError("duplicate input in evaluation corpus")
    graph = model.graph()
    weights = load_weights(args.weights, graph.weights)
    norms = [op["id"] for op in graph.ops if op["kernel"].startswith("layernorm")]
    sites = [op["id"] for op in graph.ops if op["kernel"].startswith(("layernorm", "linear_rows_panel"))]
    args.out.mkdir(parents=True, exist_ok=False)

    def execute(trial, indices, observe):
        outputs, states = [], []
        with tempfile.TemporaryDirectory(dir=args.out) as folder:
            fn, arena, view, lib = compile_checked_weight_graph(
                Path(folder), trial.circuit, weights, trial.weights)
            for i in indices:
                view("input")[:] = images[i].reshape(-1, 3)
                if fn(arena, len(arena)):
                    raise RuntimeError(f"generated execution failed at image {i}")
                outputs.append(view("output")[0].copy())
                if observe:
                    states.append({s: view(s).copy() for s in observe})
        return np.stack(outputs), states

    report, outputs = sweep(graph, sites, norms, execute, labels, (10, 20))
    report.update(checkpoint_sha256=model.SHA256,
                  images_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
                  labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest())
    np.savez(args.out / "logits.npz", **outputs)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["held_out"], indent=2))


if __name__ == "__main__":
    main()
