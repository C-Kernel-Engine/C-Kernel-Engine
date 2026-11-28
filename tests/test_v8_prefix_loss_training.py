"""Train one readout through the shared generated backward and AdamW path."""

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from version.v8.decision.build_karpo_readout_training import build_training_ir
from version.v8.scripts.lower_circuit_training_v8 import training_registry


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "version/v7/scripts"))
import codegen_train_runtime_v7 as codegen
import generate_train_layout_v7 as planner
import lower_ir2_backward_v7 as backward


@pytest.mark.parametrize("released", [False, True], ids=["synthetic", "released_karpo"])
def test_generated_prefix_loss_updates_overlapping_readout_rows(tmp_path, released):
    torch = pytest.importorskip("torch")
    engine = ROOT / "build/libckernel_engine.so"
    if not engine.exists():
        pytest.skip("native engine is required for generated training")
    registry = training_registry()
    rules = json.loads((ROOT / "version/v8/scripts/grad_rules_v8.json").read_text())
    bindings = json.loads((ROOT / "version/v7/kernel_maps/kernel_bindings.json").read_text())
    if released:
        location = os.environ.get("CK_KARPO_TRAINING_ASSETS")
        if not location:
            pytest.skip("set CK_KARPO_TRAINING_ASSETS to the pinned readout and marker capture")
        from safetensors.numpy import load_file

        weights, capture = (Path(location) / name for name in ("readout.safetensors", "markers.npz"))
        with weights.open("rb") as asset:
            assert hashlib.file_digest(asset, "sha256").hexdigest() == (
                "e290da9edde55094aff5aa26c7b6d0f5a65b08eac590570af35a2c6fb0d6983e")
        with capture.open("rb") as asset:
            assert hashlib.file_digest(asset, "sha256").hexdigest() == (
                "806ffd1ae21baf69b9c9cf9e3df71a0f345ebc6177be152aeb61db3539cc758b")
        initial = load_file(weights)["weight"]
        with np.load(capture, allow_pickle=False) as data:
            hidden, counts = data["hidden"], data["counts"]
        np.testing.assert_array_equal(counts, [2, 3])
        labels = np.array([1, 0], np.int32)
    else:
        rng = np.random.default_rng(1936)
        initial = rng.standard_normal((5, 8), dtype=np.float32) * np.float32(.15)
        hidden = rng.standard_normal((3, 8), dtype=np.float32)
        counts = np.array([2, 3, 1], np.int32)
        labels = np.array([1, 0, 0], np.int32)
    graph = build_training_ir(initial, len(counts))
    ir = backward.synthesize_ir2_backward(
        graph, registry, bindings, rules, strict=True, allow_partial=False, checkpoint_policy="none",
    )
    manifest = {"config": ir["config"]}
    layout = planner.build_layout(ir, manifest, 64, strict=True)
    source, summary = codegen.generate_c(ir, registry, manifest=manifest, layout=layout)
    assert summary["skipped_ops"] == []
    assert summary["parameter_gradient_order"] == ["readout.weight"]
    assert summary["evaluation_loss_ops"] == 1
    assert summary["init_weight_order"] == ["readout.weight"]
    generated = tmp_path / "train.c"
    generated.write_text(source)
    library = tmp_path / "train.so"
    subprocess.run([
        os.environ.get("CC", "cc"), "-O2", "-shared", "-fPIC", f"-DCK_NUM_TOKENS={len(counts)}",
        "-I" + str(ROOT / "include"), str(generated), str(ROOT / "src/kernels/linear_rows_checked.c"),
        str(engine), "-Wl,-rpath," + str(engine.parent),
        "-lm", "-o", str(library),
    ], check=True)
    lib = C.CDLL(str(library))
    fp, ip = C.POINTER(C.c_float), C.POINTER(C.c_int32)
    ptr = lambda a: a.ctypes.data_as(fp if a.dtype == np.float32 else ip)
    signatures = {
        "init": [fp, ip, C.c_int],
        "set_batch_with_i32_ex": [ip, ip, C.c_int, ip, C.c_size_t],
        "set_float_inputs_ex": [fp, C.c_size_t],
        "eval_step": [fp],
        "step_with_i32_ex": [ip, ip, C.c_int, ip, C.c_size_t, fp, C.c_float],
    }
    for name, args in signatures.items():
        fn = getattr(lib, "ck_train_" + name)
        fn.argtypes, fn.restype = args, C.c_int
    lib.ck_train_free.argtypes, lib.ck_train_free.restype = [], None

    def export(kind, elements):
        out = np.empty(elements, np.float32)
        fn = getattr(lib, "ck_train_export_" + kind + "_snapshot")
        fn.argtypes, fn.restype = [fp, C.c_int], C.c_int
        assert fn(ptr(out), elements) == elements
        return out

    rate = .03
    reference_weight = torch.tensor(initial, requires_grad=True)
    optimizer = torch.optim.AdamW([reference_weight], lr=rate, weight_decay=.01, foreach=False)
    ids = np.zeros(len(counts), dtype=np.int32)
    metadata = np.concatenate([counts, labels])
    sizes = np.array([initial.size], np.int32)
    args = (ptr(ids), ptr(ids), ids.size, ptr(metadata), metadata.size)
    x = torch.from_numpy(hidden)
    losses = []
    try:
        assert lib.ck_train_init(ptr(initial), ptr(sizes), sizes.size) == 1
        assert lib.ck_train_set_float_inputs_ex(ptr(hidden), hidden.size) == hidden.size
        assert lib.ck_train_set_batch_with_i32_ex(*args) > 0
        eval_loss = C.c_float()
        assert lib.ck_train_eval_step(C.byref(eval_loss)) > 0
        np.testing.assert_array_equal(export("weight", initial.size), initial.ravel())
        np.testing.assert_array_equal(export("optimizer_state", initial.size * 2), 0)
        assert lib.ck_train_get_opt_step() == 0
        for index in range(5):
            optimizer.zero_grad()
            logits = x @ reference_weight.T
            loss = torch.stack([
                torch.nn.functional.cross_entropy(row[:count][None], torch.tensor([int(label)]))
                for row, count, label in zip(logits, counts, labels, strict=True)
            ]).mean()
            loss.backward()
            native_loss = C.c_float()
            assert lib.ck_train_step_with_i32_ex(*args, C.byref(native_loss), rate) > 0
            losses.append(native_loss.value)
            assert native_loss.value == pytest.approx(loss.item(), abs=3e-6)
            if index == 0:
                assert native_loss.value == eval_loss.value
                assert np.all(np.any(reference_weight.grad[:3].numpy() != 0, axis=1))
            gradient = export("parameter_gradient", initial.size).reshape(initial.shape)
            np.testing.assert_allclose(gradient, reference_weight.grad.numpy(), atol=2e-6, rtol=3e-5)
            np.testing.assert_array_equal(gradient[int(counts.max()):], 0)
            optimizer.step()
            np.testing.assert_allclose(export("weight", initial.size).reshape(initial.shape),
                                       reference_weight.detach().numpy(), atol=3e-6, rtol=3e-5)
            moments = np.concatenate([
                optimizer.state[reference_weight][key].numpy().ravel() for key in ("exp_avg", "exp_avg_sq")
            ])
            np.testing.assert_allclose(export("optimizer_state", initial.size * 2), moments,
                                       atol=3e-7, rtol=3e-5)
        assert losses[-1] < losses[0]
        print(f"generated head loss {losses[0]:.8g} -> {losses[-1]:.8g}")
        with torch.no_grad():
            expected_final = torch.stack([
                torch.nn.functional.cross_entropy(row[:count][None], torch.tensor([int(label)]))
                for row, count, label in zip(x @ reference_weight.T, counts, labels, strict=True)
            ]).mean().item()
        counts_before_rejection = lib.ck_train_get_opt_step()
        invalid = metadata.copy()
        invalid[0] = 0
        snapshot = export("weight", initial.size)
        assert lib.ck_train_step_with_i32_ex(
            ptr(ids), ptr(ids), ids.size, ptr(invalid), invalid.size, C.byref(native_loss), rate,
        ) < 0
        assert lib.ck_train_get_opt_step() == counts_before_rejection
        np.testing.assert_array_equal(export("weight", initial.size), snapshot)
        lib.ck_train_free()
        assert lib.ck_train_init(ptr(snapshot), ptr(sizes), sizes.size) == 1
        assert lib.ck_train_set_float_inputs_ex(ptr(hidden), hidden.size) == hidden.size
        assert lib.ck_train_set_batch_with_i32_ex(*args) > 0
        assert lib.ck_train_eval_step(C.byref(eval_loss)) > 0
        assert eval_loss.value == pytest.approx(expected_final, abs=3e-6)
        assert lib.ck_train_get_opt_step() == 0
    finally:
        lib.ck_train_free()
