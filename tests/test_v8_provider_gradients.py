"""Small independent adjoint checks for v8 training and gradient providers."""

import ctypes as ct
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tests.v8_provider_helpers import bf16_bits, engine, invoke, values


size = ct.c_size_t


def check(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=3e-6, atol=2e-6)


def test_grouped_causal_gradient(engine):
    q = values(4, 5, 16).requires_grad_()
    k = values(2, 5, 16, seed=2).requires_grad_()
    v = values(2, 5, 16, seed=3).requires_grad_()
    dy = values(4, 5, 16, seed=4)
    score = q @ k.repeat_interleave(2, dim=0).transpose(1, 2) / 4
    mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    prob = score.masked_fill(mask, -torch.inf).softmax(-1)
    (prob @ v.repeat_interleave(2, dim=0)).backward(dy)
    grads = [torch.full_like(t, torch.nan) for t in (q, k, v)]
    scratch = torch.zeros_like(prob)
    invoke(engine, "attention_backward_causal_head_major_gqa",
           dy, q, k, v, prob, *grads, scratch, 4, 2, 5, 16, 16, 5)
    for grad, x in zip(grads, (q, k, v)):
        check(grad, x.grad)


def test_embedding_gradient(engine):
    ids = np.array([5, 1, 1, 4], dtype="i4")
    table = values(7, 16).requires_grad_()
    pos = values(4, 16, seed=3).requires_grad_()
    dy = values(4, 16, seed=4)
    (table[ids] + pos).backward(dy)
    dt, dp = torch.zeros_like(table), torch.zeros_like(pos)
    invoke(engine, "embedding_backward", ids, 4, dy, dt, dp, 7, 16, 16, 4, 1)
    check(dt, table.grad)
    check(dp, pos.grad)


def test_indexed_rows_gradient(engine):
    ids = np.array([3, 2, 3, 0], dtype="i4")
    table = values(7, 17).requires_grad_()
    dy = values(4, 17, seed=2)
    out = torch.full_like(dy, torch.nan)
    grad, scratch = torch.full_like(table, torch.nan), torch.empty_like(table)
    dims = size(4), size(7), size(17)
    assert invoke(engine, "ck_indexed_rows_f32", table, size(119), ids, size(4),
                  out, size(68), *dims, status=True) == 0
    ref = table[ids]
    check(out, ref)
    ref.backward(dy)
    assert invoke(engine, "ck_indexed_rows_backward_f32", dy, size(68), ids, size(4),
                  grad, size(119), scratch, size(119), *dims, status=True) == 0
    check(grad, table.grad)


def test_projection_gradient(engine):
    x = values(7, 32).requires_grad_()
    w = values(16, 32, seed=2).requires_grad_()
    b = values(16, seed=3).requires_grad_()
    dy = values(7, 16, seed=4)
    F.linear(x, w, b).backward(dy)
    dx, dw = torch.zeros_like(x), torch.zeros_like(w)
    before = values(16, seed=5)
    db = before.clone()
    invoke(engine, "fc2_backward_kernel", dy, x, w, dx, dw, db, 7, 32, 16, 1)
    check(dx, x.grad)
    check(dw, w.grad)
    check(db, b.grad + before)


def test_bf16_bias_gradient(engine):
    x = values(5, 17).requires_grad_()
    w = values(13, 17, seed=2).requires_grad_()
    b = values(13, seed=3).requires_grad_()
    dy = values(5, 13, seed=4)
    F.linear(x, w, b).backward(dy)
    dx, dw, db = (torch.full_like(t, torch.nan) for t in (x, w, b))
    scratch = torch.empty(dx.numel() + dw.numel() + db.numel())
    rc = invoke(engine, "ck_projection_bf16_train_bias_backward", dy, size(65),
                bf16_bits(x.detach()), size(85), bf16_bits(w.detach()), size(221),
                dx, size(85), dw, size(221), db, size(13), scratch, size(scratch.numel()),
                size(5), size(17), size(13), status=True)
    assert rc == 0
    for a, t in zip((dx, dw, db), (x, w, b)):
        check(a, t.grad)


def test_residual_gradient(engine):
    x = values(3, 33).requires_grad_()
    y = values(3, 33, seed=2).requires_grad_()
    out, dx, dy = (torch.zeros_like(x) for _ in range(3))
    z = x + y
    assert invoke(engine, "add_rows_checked_f32", x, size(99), y, size(99),
                  out, size(99), size(99), status=True) == 0
    check(out, z)
    grad = values(3, 33, seed=5)
    z.backward(grad)
    invoke(engine, "ck_residual_add_backward", grad, dx, dy, 3, 33)
    check(dx, x.grad)
    check(dy, y.grad)


@pytest.mark.parametrize("op", ["swiglu", "relu2"])
def test_activation_gradient(engine, op):
    x = values(3, 34 if op == "swiglu" else 17).requires_grad_()
    dy = values(3, 17, seed=2)
    dx = torch.full_like(x, torch.nan)
    if op == "relu2":
        x.relu().square().backward(dy)
        invoke(engine, "relu2_backward", x, dy, dx, size(x.numel()))
    else:
        a, b = x.chunk(2, 1)
        (F.silu(a) * b).backward(dy)
        invoke(engine, "swiglu_backward_exact", x, dy, dx, 3, 17)
    check(dx, x.grad)


@pytest.mark.parametrize("pairwise", [False, True])
def test_rotary_gradient(engine, pairwise):
    theta = torch.outer(torch.arange(6), 10000. ** (-torch.arange(8) / 8))
    cos, sin = theta.cos(), theta.sin()
    incoming = values(4, 3, 16), values(2, 3, 16, seed=4)
    grads = [torch.full_like(x, torch.nan) for x in incoming]
    op = "rope_backward_qk" + ("_pairwise_with_rotary_dim" if pairwise else "")
    invoke(engine, op, *incoming, *grads, cos, sin, 4, 2, 3, 16, 16, 3, *((16,) if pairwise else ()))
    for dy, dx in zip(incoming, grads):
        x = values(*dy.shape).requires_grad_()
        a, b = (x[..., ::2], x[..., 1::2]) if pairwise else x.chunk(2, -1)
        parts = a*cos[3:] - b*sin[3:], a*sin[3:] + b*cos[3:]
        y = torch.stack(parts, -1).flatten(-2) if pairwise else torch.cat(parts, -1)
        y.backward(dy)
        check(dx, x.grad)


@pytest.mark.parametrize("op", ["relu2", "swiglu"])
def test_expert_gradient(engine, op):
    ids = np.array([[1, 0], [2, 1], [0, 1]], dtype="i4")
    x = values(3, 8).requires_grad_()
    route = values(3, 2, seed=2).requires_grad_()
    up = (values(4, 11, 8, seed=3) / 8).requires_grad_()
    down = (values(4, 8, 11, seed=4) / 8).requires_grad_()
    gate = (values(4, 11, 8, seed=5) / 8).requires_grad_()
    weights = (gate, up, down) if op == "swiglu" else (up, down)
    dy = values(3, 8, seed=6)
    out = []
    for r in range(3):
        z = 0
        for expert, scale in zip(ids[r], route[r]):
            h = up[expert] @ x[r]
            act = h.relu().square() if op == "relu2" else F.silu(gate[expert] @ x[r]) * h
            z = z + scale * (down[expert] @ act)
        out.append(z)
    torch.stack(out).backward(dy)
    inputs = (x, route, *weights)
    grads = [torch.zeros_like(t) for t in inputs]
    invoke(engine, f"moe_{op}_expert_backward_f32", dy, x, ids, route, *weights, *grads,
           3, 8, 11, 4, 2)
    for result, t in zip(grads, inputs):
        check(result, t.grad)


def test_shared_gradient(engine):
    x = values(3, 8).requires_grad_()
    routed = values(3, 8, seed=2).requires_grad_()
    gate = (values(11, 8, seed=3) / 8).requires_grad_()
    up = (values(11, 8, seed=4) / 8).requires_grad_()
    down = (values(8, 11, seed=5) / 8).requires_grad_()
    dy = values(3, 8, seed=6)
    branch = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T
    (routed + branch).backward(dy)
    inputs = (x, routed, gate, up, down)
    grads = [torch.zeros_like(t) for t in inputs]
    invoke(engine, "moe_swiglu_shared_backward_f32", dy, x, gate, up, down, *grads, 3, 8, 11)
    for result, t in zip(grads, inputs):
        check(result, t.grad)


def replay_backward(root, spec, args):
    """Run the same numerical oracle through a standalone emitted consumer."""
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_provider_replay

    provider = spec["id"]
    path = root / provider
    path.mkdir()
    abi = spec["call_abi"]["params"]
    declarations = spec["impl"]["c_declaration"].split("(", 1)[1].split(")")[0].split(",")
    params = []
    for param, declaration in zip(abi, declarations, strict=True):
        name = param["name"]
        assert declaration.endswith(name)
        params.append({"name": name, "c_type": declaration.removesuffix(name).strip()})
    entry = {"function": f"ck_replay_{provider}", "params": params}
    call = {
        "template_op_id": "backward",
        "function": spec["impl"]["function"],
        "call_abi": {"kernel_id": provider, "source_file": f"{provider}.json"},
        "args": [{"name": p["name"], "source": p["source"], "expr": p["name"]} for p in abi],
        "returns_status": False,
    }
    _, _, _, library, _ = compile_checked_provider_replay(
        path, entry, [call], mode="backward", provider_warnings="report")
    assert invoke(library, entry["function"], *args, status=True) == 0


def test_generated_backward(tmp_path):
    test_add_vjp(tmp_path)
    for provider in ACTIVATIONS:
        test_activation_vjp(tmp_path, provider)
    for provider in FROZEN_GEMMS:
        test_frozen_gemm_vjp(tmp_path, provider)


def invoke_backward(engine, provider, **buffers):
    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps"
    spec = json.loads((path / f"{provider}.json").read_text())
    assert spec["modes"]["backward"] and not spec["modes"]["inference"]
    params = spec["call_abi"]["params"]
    assert set(buffers) == {p["name"] for p in params}
    args = [buffers[p["source"].split(":")[1]] for p in params]
    if isinstance(engine, Path):
        replay_backward(engine, spec, args)
    else:
        invoke(engine, spec["impl"]["function"], *args)
    return spec


ACTIVATIONS = [
    "relu_backward", "relu_backward_bf16", "sigmoid_backward", "sigmoid_backward_bf16",
    "gelu_backward_exact", "gelu_backward_exact_bf16", "swiglu_backward", "swiglu_backward_bf16",
]


@pytest.mark.parametrize("provider", ACTIVATIONS)
def test_activation_vjp(engine, provider):
    op = provider.split("_")[0]
    bf16 = provider.endswith("_bf16")
    rows, width = 3, 37
    x = values(rows, width * (2 if op == "swiglu" else 1))
    x[0, :5] = torch.tensor([-6., -1., 0., 1., 6.])
    x.requires_grad_()
    dy = values(rows, width, seed=7)
    args = {}
    if op == "swiglu":
        gate, up = x.chunk(2, dim=1)
        y = F.silu(gate) * up
        args.update(tokens=rows, dim=width)
    else:
        args.update(n=size(x.numel()))
        if bf16 and op in ("gelu", "sigmoid"):
            for name in ("input", "d_input", "d_output"):
                args["scratch_" + name] = torch.full_like(x, torch.nan)
        y = F.gelu(x, approximate="tanh") if op == "gelu" else getattr(torch, op)(x)
    y.backward(dy)
    inp, grad = (x.detach().clone(), dy.clone())
    dx = torch.full((rows, x.shape[1]), torch.nan)
    if bf16:
        inp, grad, dx = map(bf16_bits, (inp, grad, dx))
    invoke_backward(engine, provider, input=inp, d_output=grad, d_input=dx, **args)
    if bf16:
        np.testing.assert_array_equal(inp, bf16_bits(x.detach()))
        np.testing.assert_array_equal(grad, bf16_bits(dy))
        actual = torch.from_numpy(dx).view(torch.bfloat16).float()
        torch.testing.assert_close(actual, x.grad, atol=2e-6, rtol=0.004)
    else:
        assert torch.equal(inp, x) and torch.equal(grad, dy)
        if op in ("sigmoid", "swiglu"):
            # Both fast SIMD paths approximate sigmoid. Keep tighter bounds for GELU and ReLU.
            torch.testing.assert_close(dx, x.grad, atol=2e-5, rtol=1e-4)
        else:
            check(dx, x.grad)


def test_add_vjp(engine):
    a, b = [values(3, 37, seed=i).requires_grad_() for i in (3, 4)]
    dy = values(3, 37)
    (a + b).backward(dy)
    da, db = [bf16_bits(torch.full_like(dy, torch.nan)) for _ in range(2)]
    invoke_backward(engine, "add_backward_bf16", d_y=bf16_bits(dy), d_a=da, d_b=db,
                    n=size(dy.numel()))
    np.testing.assert_array_equal(da, bf16_bits(a.grad))
    np.testing.assert_array_equal(db, bf16_bits(b.grad))


FROZEN_GEMMS = [
    f"gemm_{q}_backward" for q in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k")
]


@pytest.mark.parametrize("provider", FROZEN_GEMMS)
def test_frozen_gemm_vjp(engine, provider):
    from tests.test_v8_packed_lora_training import block, FORMATS

    quant = provider.removeprefix("gemm_").removesuffix("_backward")
    rng = np.random.default_rng(942)
    rows, channels, blocks = 3, 5, 3
    width = blocks * FORMATS[quant][1]
    raw, logical = zip(*(block(quant, rng) for _ in range(channels * blocks)))
    packed = np.frombuffer(b"".join(raw), dtype=np.uint8).copy()
    weights = torch.tensor(np.stack(logical), dtype=torch.float32).reshape(channels, width)
    x = values(rows, width).requires_grad_()
    dy = values(rows, channels, seed=13)
    (x @ weights.T).backward(dy)
    guarded = torch.full((rows * width + 2,), torch.nan)
    dx = guarded[1:-1].view_as(x)
    spec = invoke_backward(engine, provider, dX=dx, W=packed, dY=dy,
                           M=channels, N=rows, K=width)
    assert spec["shape_constraints"]["K_multiple"] == FORMATS[quant][1]
    assert spec["quant"]["weight"] == quant
    assert packed.tobytes() == b"".join(raw)
    assert torch.isnan(guarded[[0, -1]]).all()
    check(dx, x.grad)
