"""Separate generated C and PyTorch processes on the seed-11 DeltaNet mail fixture."""

import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def oracle(a, t, dtype, answer):
    import torch
    import torch.nn.functional as F

    ids = torch.LongTensor(a["ids"])
    order = t["init_weight_order"]
    flat = torch.tensor(a["initial"], dtype=dtype)
    w = {
        name: x.clone().requires_grad_()
        for name, x in zip(order, flat.split(t["init_weight_numel"]))
    }

    def norm(x, gamma):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * gamma

    x = F.embedding(ids[:-1], w["token_emb"].view(64, 16))
    for layer in range(2):

        def weight(name):
            return w[f"layer.{layer}." + name]

        def lin(x, name):
            return F.linear(x, weight(name).view(-1, x.shape[-1]))

        u = norm(x, weight("attn_norm"))
        proj = lin(u, "attn_qkv")
        conv = F.conv1d(
            F.pad(proj.T, (3, 0)), weight("ssm_conv1d").view(96, 1, 4), groups=96
        )
        q, k, v = F.silu(conv.T).reshape(32, 3, 2, 16).unbind(1)
        q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
        g = F.softplus(lin(u, "ssm_alpha") + weight("ssm_dt_bias")) * weight("ssm_a")
        beta = lin(u, "ssm_beta").sigmoid()
        mem = torch.zeros(2, 16, 16, dtype=dtype)
        reads = []
        for i in range(32):
            retained = g[i].exp()[:, None, None] * mem
            estimate = (retained * k[i, :, :, None]).sum(1)
            update = beta[i, :, None] * (v[i] - estimate)
            mem = retained + k[i, :, :, None] * update[:, None, :]
            reads.append((mem * q[i, :, :, None]).sum(1) / 4)
        z = F.silu(lin(u, "attn_gate"))
        hidden = norm(torch.stack(reads), weight("ssm_norm")).flatten(1) * z
        out = lin(hidden, "ssm_out")
        x = x + out
    out.retain_grad()
    logits = F.linear(norm(x, w["final_ln_weight"]), w["output.weight"].view(64, 16))
    loss = (
        F.cross_entropy(logits[-1:], ids[-1:])
        if answer
        else F.cross_entropy(logits, ids[1:])
    )
    loss.backward()
    grad = torch.cat([w[k].grad for k in t["parameter_gradient_order"]])
    return (
        loss.item(),
        logits.detach().numpy(),
        grad.numpy(),
        hidden.detach().numpy(),
        out.grad.numpy(),
    )


def replay(a, torch):
    """Compare identical gradient sequences both cumulatively and from identical prior state."""
    weights = torch.tensor(a["initial"], requires_grad=True)
    opt = torch.optim.AdamW(
        [weights],
        lr=0.003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    errors = np.zeros((2, 3))
    for i, grad in enumerate(a["grad"]):
        weights.grad = torch.tensor(grad)
        opt.step()
        state = opt.state[weights]
        m, v = a["moments"][i].reshape(2, -1)
        expected = (a["updated"][i], m, v)

        def measure(row):
            for j, (actual, want) in enumerate(
                zip((weights.detach(), state["exp_avg"], state["exp_avg_sq"]), expected)
            ):
                assert np.isfinite(actual.numpy()).all() and np.isfinite(want).all()
                errors[row, j] = max(
                    errors[row, j], float(np.abs(actual.numpy() - want).max())
                )

        measure(0)
        if i == 0:
            measure(1)
            continue
        # Re-evaluate just this step from native w, m, v and step i. Keep
        # the independent cumulative PyTorch state for the next iteration.
        prior_m, prior_v = a["moments"][i - 1].reshape(2, -1)
        tensors = (
            weights.detach(),
            state["exp_avg"],
            state["exp_avg_sq"],
            state["step"],
        )
        snap = [x.clone() for x in tensors]
        for target, value in zip(tensors, (a["updated"][i - 1], prior_m, prior_v, i)):
            target.copy_(torch.as_tensor(value))
        opt.step()
        measure(1)
        for target, value in zip(tensors, snap):
            target.copy_(value)
    return errors


def run_native(path, *args):
    if not (ROOT / "build/libckernel_engine.so").is_file():
        pytest.skip("build/libckernel_engine.so is required")
    subprocess.run(
        [sys.executable, "tests/deltanet_mail_v8.py", str(path), *args],
        cwd=ROOT,
        check=True,
        env=dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            CK_NUM_THREADS="1",
        ),
    )


@pytest.mark.parametrize("objective", ["all", "answer"])
def test_deltanet_mail(tmp_path, objective, record_property):
    torch = pytest.importorskip("torch")
    path = tmp_path / objective
    run_native(path, "--layers", "2", "--objective", objective, "--probe")
    with np.load(path / "native.npz") as data:
        a = dict(data)
    t = json.loads((path / "summary.json").read_text())
    answer = objective == "answer"
    idx = (
        sum(t["init_weight_numel"][: t["init_weight_order"].index("layer.1.ssm_out")])
        + 5
    )
    beta = sum(
        t["init_weight_numel"][: t["init_weight_order"].index("layer.0.ssm_beta")]
    )
    assert idx == 5597
    from version.v8.scripts.run_training_certification_v8 import check_mean_ce

    targets = a["ids"][1:].copy()
    if answer:
        targets[:-1] = -100
        assert np.linalg.norm(a["db"][:-1]) > 0, "prompt recurrence disconnected"
    supervision = check_mean_ce(a["logits"], a["dlogits"], targets, 64)
    assert supervision["passed"], supervision
    active = np.flatnonzero(np.any(a["dlogits"] != 0, axis=1))
    np.testing.assert_array_equal(active, [31] if answer else np.arange(32))

    def dot(h, d):
        return h[:, 5].astype("d") * d[:, 0].astype("d")

    terms = dot(a["hidden"], a["dy"])
    gradient = a["grad"][0]
    # Reconstruct native reductions independently in FP64.
    np.testing.assert_allclose(terms.sum(), gradient[idx], atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(
        a["x"][:, 0].astype("d") @ a["db"][:, 0].astype("d"),
        gradient[beta],
        atol=1e-10,
        rtol=1e-6,
    )
    diagnostics = dict(
        supervision=supervision,
        saved_reads=int(a["reads"]),
        cke=float(gradient[idx]),
        native_dot=float(terms.sum()),
        absolute_sum=float(abs(terms).sum()),
    )
    for dtype in (torch.float32, torch.float64):
        loss, logits, grad, hidden, dy = oracle(a, t, dtype, answer)

        def first_step(g):
            return float(a["initial"][idx]) * (1 - 0.003 * 0.01) - 0.003 * float(g) / (
                abs(float(g)) + 1e-8
            )

        np.testing.assert_allclose(
            first_step(gradient[idx]), a["updated"][0, idx], atol=1.2e-7, rtol=0
        )
        diagnostics[str(dtype)] = dict(
            gradient=float(grad[idx]),
            max_gradient_error=float(abs(grad - gradient).max()),
            predicted_update_gap=abs(first_step(grad[idx]) - first_step(gradient[idx])),
            reference_dot=float(dot(hidden, dy).sum()),
            native_hidden_dot=float(dot(a["hidden"], dy).sum()),
            native_dy_dot=float(dot(hidden, a["dy"]).sum()),
        )
        assert np.isfinite(gradient).all() and np.isfinite(grad).all()
        np.testing.assert_allclose(a["loss"], loss, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(a["logits"], logits, atol=5e-6, rtol=1e-6)
        np.testing.assert_allclose(a["hidden"], hidden, atol=5e-6, rtol=1e-6)
        if not answer:
            np.testing.assert_allclose(gradient, grad, atol=3e-6, rtol=1e-5)
            np.testing.assert_allclose(a["dy"], dy, atol=1e-7, rtol=1e-5)
        # Mean CE over one answer has a different scale. Check unscaled
        # relative errors per tensor so a large embedding cannot hide a gate.
        parts = np.cumsum(t["init_weight_numel"])[:-1]
        relative = {}
        for key, native, ref in zip(
            t["init_weight_order"] + ["out.grad"],
            np.split(gradient, parts) + [a["dy"]],
            np.split(grad, parts) + [dy],
        ):
            delta = np.linalg.norm(native - ref)
            norm = np.linalg.norm(ref)
            assert delta <= 1e-5 * norm, (key, delta, norm)
            relative[key] = float(delta / norm) if norm else 0.0
        diagnostics[str(dtype)]["relative_l2"] = relative
    if not answer:
        assert abs(gradient[idx]) < 1e-4 * abs(terms).sum(), "lost cancellation fixture"
    errors = replay(a, torch)
    record_property(
        "deltanet_mail",
        json.dumps(
            dict(
                diagnostics,
                replay=dict(
                    zip(
                        ("cumulative", "matched"),
                        [
                            dict(zip(("weight", "m", "v"), row))
                            for row in errors.tolist()
                        ],
                    )
                ),
            )
        ),
    )
    assert errors[1, 0] <= 1.2e-7, errors
    assert errors[0, 0] < 1e-6, errors
    if not answer:
        assert np.all(errors[:, 1:] < 6e-8), errors
    else:
        # FP32 (1-beta2) differs from double by about 13 ppm.
        peak = np.abs(a["moments"].reshape(16, 2, -1)).max(axis=(0, 2))
        assert np.all(errors[:, 1:] < peak * [2e-6, 2e-5]), errors

    sys.audit("cke.training.certified", *json.loads((path / "observed.json").read_text()))


def test_answer_objective_learns_heldout_days(tmp_path, record_property):
    path = tmp_path / "swiglu"
    run_native(path, "--swiglu", "--steps", "5000")
    result = json.loads((path / "result.json").read_text())
    record_property("heldout_curve", json.dumps(result))
    first, last = result["curve"][0], result["curve"][-1]
    assert result["objective"] == "answer" and last[0] == 5000
    assert last[5] >= 0.9 and last[6] < first[6], result


def test_adamw_decay_only_replay():
    """Isolate cumulative FP32 decay drift in vector lanes and a scalar tail."""
    if not (ROOT / "build/libckernel_engine.so").is_file():
        pytest.skip("build/libckernel_engine.so is required")
    torch = pytest.importorskip("torch")
    from tests.check_optimizer_parity_v8 import _load_lib, _ptr

    lib = _load_lib()
    # This value distinguishes rounded decay from a combined gradient update.
    native = np.full(33, 1.0038254, dtype=np.float32)
    grad, m, v = (np.zeros_like(native) for _ in range(3))
    reference = torch.tensor(native, requires_grad=True)
    reference.grad = torch.zeros_like(reference)
    opt = torch.optim.AdamW([reference], lr=0.003, weight_decay=0.01, foreach=False)
    for step in range(1, 17):
        opt.step()
        lib.adamw_update_f32(
            _ptr(grad), _ptr(native), _ptr(m), _ptr(v), native.size,
            0.003, 0.9, 0.999, 1e-8, 0.01, step,
        )
    np.testing.assert_array_equal(native, reference.detach().numpy())
    assert not np.any(m) and not np.any(v)
