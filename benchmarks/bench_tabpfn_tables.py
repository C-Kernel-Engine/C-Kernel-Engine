"""Replay raw labeled tables against the native CLI and the released v1 oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import typing

import numpy as np

ORACLE_COMMIT = "bef0cf257f3c4c519a2f8e301e0b81a26ae73aff"
CHECKPOINT_SHA256 = "3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392"


def table(dataset, seed, train, queries):
    from sklearn import datasets

    rng = np.random.default_rng(seed)
    if dataset == "centers":
        labels = np.repeat(np.arange(3), 100)
        features = np.eye(3)[labels] * 4 + rng.normal(0, .7, (len(labels), 3))
    elif dataset == "xor":
        features = rng.uniform(-1, 1, (300, 4))
        labels = (features[:, 0] * features[:, 1] > 0).astype(int)
    else:
        features, labels = getattr(datasets, "load_" + dataset)(return_X_y=True)
    classes = len(np.unique(labels))
    groups = [rng.permutation(np.where(labels == c)[0]) for c in range(classes)]
    context = [groups[i % classes][i // classes] for i in range(train)]
    held_out = rng.choice(np.setdiff1d(np.arange(len(labels)), context), queries, replace=False)
    return features[np.r_[context, held_out]].astype(np.float32), labels[context], labels[held_out]


def write_table(path, features, labels):
    lines = [f"{features.shape[1]} {len(np.unique(labels))}"]
    for i, row in enumerate(features):
        prefix = f"{labels[i]} " if i < len(labels) else ""
        lines.append(prefix + " ".join(format(float(value), ".9g") for value in row))
    path.write_text("\n".join(lines) + "\n")


def run(bundle, files, raw):
    args = [bundle / "classify", *(["--logits"] if raw else []), bundle / "weights.arena", *files]
    proc = subprocess.run(args, capture_output=True, text=True, check=True,
                          env=dict(os.environ, CK_TABPFN_TIMING="1"))
    scores = [np.fromstring(row, sep=" ") for row in proc.stdout.splitlines()]
    elapsed = [float(line.split()[1]) for line in proc.stderr.splitlines()
               if line.startswith("request_ms ")]
    if len(elapsed) != len(files):
        raise ValueError("missing native request timing")
    return scores, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--bundle12", required=True, type=Path, help="12 training rows and 3 queries")
    parser.add_argument("--bundle64", required=True, type=Path, help="64 training rows and 16 queries")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", args.oracle, "rev-parse", "HEAD"], text=True).strip()
    with args.checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256 or revision != ORACLE_COMMIT:
            raise ValueError("expected the pinned v1 publisher source and epoch-42 checkpoint")
    sys.path.insert(0, str(args.oracle.resolve()))
    import torch
    import torch.nn.modules.transformer as transformer
    transformer.Optional = typing.Optional  # Compatibility with the original v1 release.
    from tabpfn.scripts.model_builder import load_model_only_inference
    from tabpfn.scripts.transformer_prediction_interface import transformer_predict

    torch.set_num_threads(1)
    (_, _, model), config = load_model_only_inference(args.checkpoint.parent, args.checkpoint.name, "cpu")
    args.output.mkdir(parents=True, exist_ok=False)
    report = []
    passed = True
    for n, q, bundle in [(12, 3, args.bundle12), (64, 16, args.bundle64)]:
        files, cases = [], []
        for dataset in ("iris", "wine", "breast_cancer", "digits", "centers", "xor"):
            for seed in (15, 32, 67, 81):
                x, y, truth = table(dataset, seed, n, q)
                path = args.output / f"{dataset}-{n}-{seed}.txt"
                write_table(path, x, y)
                captured = []
                hook = model.decoder.register_forward_hook(
                    lambda module, inputs, out: captured.append(out[-q:, 0].detach().numpy().copy()))
                try:
                    with torch.inference_mode():
                        probs = transformer_predict(
                            model, torch.tensor(x[:, None]), torch.tensor(y[:, None]), n,
                            inference_mode=True, preprocess_transform="none", multiclass_decoder="none",
                            N_ensemble_configurations=1,
                            normalize_with_sqrt=config.get("normalize_with_sqrt", False)).numpy()[0]
                finally:
                    hook.remove()
                logit, = captured
                files.append(path)
                cases.append((dataset, seed, truth, logit, probs))
        scores, _ = run(bundle, files, True)
        probs, timings = run(bundle, files, False)
        if len(scores) != q*len(files) or len(probs) != len(scores):
            raise ValueError("unexpected native output row count")
        for i, (dataset, seed, truth, ref_logits, ref_probs) in enumerate(cases):
            logits = np.stack(scores[i*q:(i+1)*q])
            actual = np.stack(probs[i*q:(i+1)*q])
            if actual.shape != ref_probs.shape or logits.shape != ref_logits.shape:
                raise ValueError("unexpected native output columns")
            decision = actual.argmax(1)
            ok = (np.allclose(ref_logits, logits, atol=2e-4, rtol=0)
                  and np.allclose(ref_probs, actual, atol=2e-5, rtol=0)
                  and np.array_equal(decision, ref_probs.argmax(1)))
            passed &= ok
            report.append(dict(table=files[i].name, dataset=dataset, seed=seed, train=n,
                               truth=truth.tolist(), prediction=decision.tolist(),
                               oracle_prediction=ref_probs.argmax(1).tolist(),
                               correct=int((decision == truth).sum()), parity=bool(ok),
                               max_logit_error=float(abs(logits-ref_logits).max()),
                               max_probability_error=float(abs(actual-ref_probs).max()),
                               native_request_ms=timings[i]))
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{sum(row['correct'] for row in report)} / {sum(len(row['truth']) for row in report)} labels correct")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
