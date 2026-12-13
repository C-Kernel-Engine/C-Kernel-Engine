"""Generate and train a native routing readout on frozen Joey answer features."""
import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from version.v8.decision.build_karpo_readout_training import build_training_ir
from version.v8.decision.check_joey_text import bind, check, F32, I32, PTR, SIZE
from version.v8.scripts.lower_circuit_training_v8 import training_registry
from version.v8.scripts import run_training_workflow_v8 as workflow

ROOT = Path(__file__).resolve().parents[3]
from version.v8.scripts import codegen_train_runtime_v8 as codegen
from version.v8.scripts import generate_train_layout_v8 as planner
from version.v8.scripts import lower_ir2_backward_v8 as backward


def capture(library, weights, tickets):
    lib = C.CDLL(str(library.resolve()))
    bind(lib, "ck_set_num_threads", [C.c_int], None)(8)
    init = bind(lib, "ck_model_init", [C.c_char_p])
    feature_count = bind(lib, "ck_model_decision_feature_count", [])
    block = bind(lib, "ck_model_decision_block", [PTR, C.c_int, PTR, C.c_int, PTR, PTR, PTR])
    reset = bind(lib, "ck_model_kv_cache_reset", [], None)
    close = bind(lib, "ck_model_free", [], None)
    check(init(str(weights.resolve()).encode()), "Joey initialization")
    try:
        result = np.empty((len(tickets), feature_count()), dtype="f4")
        for row, ticket in zip(result, tickets, strict=True):
            reset()
            for key in ("prefix", "suffix"):
                seq = (I32 * len(ticket[key]))(*ticket[key])
                check(block(seq, len(seq), None, 0, None, None,
                            row.ctypes.data if key == "suffix" else None), key)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite native Joey features")
        return result
    finally:
        close()


def train(features, labels, train_mask, output, verify):
    rows = len(features)
    # A seeded asymmetric start avoids exact gradient cancellations caused by equal
    # logits on every balanced example. AdamW can amplify roundoff near epsilon.
    rng = np.random.default_rng(891)
    initial = rng.normal(0, .01 / np.sqrt(features.shape[1]), (2, features.shape[1])).astype("f4")
    ir1 = build_training_ir(initial, rows)
    registry = training_registry()
    read = lambda path: json.loads((ROOT / path).read_text())
    ir2 = backward.synthesize_ir2_backward(
        ir1, registry, read("version/v7/kernel_maps/kernel_bindings.json"),
        read("version/v8/scripts/grad_rules_v8.json"), strict=True, allow_partial=False,
        checkpoint_policy="none",
    )
    manifest = {"config": ir2["config"]}
    layout = planner.build_layout(ir2, manifest, 64, strict=True)
    source, summary = codegen.generate_c(ir2, registry, manifest=manifest, layout=layout)
    if summary["skipped_ops"] or summary["parameter_gradient_order"] != ["readout.weight"]:
        raise RuntimeError("generated readout ownership mismatch")
    for name, content in (("ir1", ir1), ("ir2", ir2), ("layout", layout), ("summary", summary)):
        (output / f"{name}.json").write_text(json.dumps(content) + "\n")
    (output / "train.c").write_text(source)
    engine = ROOT / "build/libckernel_engine.so"
    lib_path = output / "train.so"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", f"-DCK_NUM_TOKENS={rows}",
                    "-I" + str(ROOT / "include"), str(output / "train.c"),
                    str(ROOT / "src/kernels/linear_rows_checked.c"), str(engine),
                    "-Wl,-rpath," + str(engine.parent), "-lm", "-o", str(lib_path)], check=True)
    lib = C.CDLL(str(lib_path.resolve()))
    workflow._configure(lib)
    init = bind(lib, "ck_train_init", [PTR, PTR, C.c_int])
    set_features = bind(lib, "ck_train_set_float_inputs_ex", [PTR, SIZE])
    set_batch = bind(lib, "ck_train_set_batch_with_i32_ex", [PTR, PTR, C.c_int, PTR, SIZE])
    evaluate = bind(lib, "ck_train_eval_step", [PTR])
    step = bind(lib, "ck_train_step_with_i32_ex", [PTR, PTR, C.c_int, PTR, SIZE, PTR, F32])
    free = bind(lib, "ck_train_free", [], None)
    # Exclude held-out examples and their labels from optimization. Pad the fixed
    # batch with training examples and use an equal number of repeats per example.
    train_x = np.ascontiguousarray(features[train_mask])
    train_y = labels[train_mask]
    indices = np.arange(rows) % len(train_x)
    if rows % len(train_x):
        raise ValueError("choose a fixed batch capacity that is a multiple of the train split size")
    batch = np.ascontiguousarray(train_x[indices])
    ids = np.zeros(rows, dtype="i4")
    counts = np.full(rows, 2, dtype="i4")
    meta = np.concatenate((counts, train_y[indices])).astype("i4")
    args = (ids.ctypes.data, ids.ctypes.data, rows, meta.ctypes.data, meta.size)
    sizes = np.array([initial.size], dtype="i4")
    loss = F32()
    lr = .001
    max_gradient_error = None
    max_moment_error = None
    try:
        if init(initial.ctypes.data, sizes.ctypes.data, 1) != 1:
            raise RuntimeError("readout initialization failed")
        if set_features(batch.ctypes.data, batch.size) != batch.size:
            raise RuntimeError("readout feature binding failed")
        if verify:
            import torch
            w = torch.tensor(initial, requires_grad=True)
            x = torch.from_numpy(batch)
            y = torch.from_numpy(train_y[indices].astype("i8"))
            oracle = torch.optim.AdamW([w], lr=lr, foreach=False)
            max_gradient_error = 0.0
            max_moment_error = 0.0
        curve = []
        start = time.perf_counter()
        for _ in range(10):
            if verify:
                oracle.zero_grad()
                expected = torch.nn.functional.cross_entropy(x @ w.T, y)
                expected.backward()
            if step(*args, C.byref(loss), lr) <= 0:
                raise RuntimeError("generated training step failed")
            curve.append(loss.value)
            if verify:
                actual = workflow._array_export(lib, "parameter_gradient")
                target = w.grad.numpy().ravel()
                np.testing.assert_allclose(actual, target, atol=3e-5, rtol=3e-4)
                np.testing.assert_allclose(loss.value, expected.item(), atol=3e-5)
                max_gradient_error = max(max_gradient_error, float(np.max(abs(actual - target))))
                oracle.step()
                moments = workflow._array_export(lib, "optimizer_state")
                reference_moments = workflow._torch_optimizer_flat(
                    torch, {"readout.weight": w}, oracle, summary
                )
                np.testing.assert_allclose(moments, reference_moments, atol=3e-5, rtol=3e-4)
                max_moment_error = max(max_moment_error,
                                       float(np.max(abs(moments - reference_moments))))
                np.testing.assert_allclose(workflow._weight_export(lib), w.detach().numpy().ravel(), atol=3e-5)
        elapsed = time.perf_counter() - start
        # Evaluate all rows through the generated C projection. Report held-out metrics only.
        features = np.ascontiguousarray(features)
        metadata = np.concatenate((counts, labels)).astype("i4")
        if set_features(features.ctypes.data, features.size) != features.size:
            raise RuntimeError("evaluation feature binding failed")
        if set_batch(*args[:3], metadata.ctypes.data, metadata.size) <= 0 or evaluate(C.byref(loss)) <= 0:
            raise RuntimeError("generated evaluation failed")
        scores = workflow.CERT._activation_snapshot(lib, summary)["act.scores"].reshape(rows, 2)
        held_out_correct = int(np.sum(scores[~train_mask].argmax(1) == labels[~train_mask]))
        np.save(output / "readout.npy", workflow._weight_export(lib).reshape(initial.shape))
        return dict(loss=curve, held_out_correct=held_out_correct, held_out_count=int(sum(~train_mask)),
                    updates=len(curve), fit_seconds=elapsed, max_gradient_error=max_gradient_error, max_moment_error=max_moment_error)
    finally:
        free()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "weights", "tickets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Compare the native update with PyTorch")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    tickets = json.loads(args.tickets.read_text())
    labels = np.asarray([row["label"] for row in tickets], dtype="i4")
    training = np.asarray([row["split"] == "train" for row in tickets], dtype=bool)
    if not training.any() or training.all() or not np.isin(labels, [0, 1]).all():
        parser.error("supply train and held-out examples with binary routing labels")
    start = time.perf_counter()
    features = capture(args.library, args.weights, tickets)
    capture_seconds = time.perf_counter() - start
    np.savez(args.output / "features.npz", features=features, labels=labels, train=training)
    report = train(features, labels, training, args.output, args.verify)
    report["feature_capture_seconds"] = capture_seconds
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
