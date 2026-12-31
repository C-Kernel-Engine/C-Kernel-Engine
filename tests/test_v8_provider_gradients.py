"""Small independent adjoint checks for v8 training and gradient providers."""

import ctypes as ct
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tests.v8_provider_helpers import bf16_bits, engine, invoke, pointwise_runtime, values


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


@pytest.mark.parametrize("provider", ["embedding_backward_f32", "embedding_backward_bf16",
                                      "embedding_backward_bf16_mixed"])
def test_embedding_accumulation(engine, provider):
    """Compare each scatter against autograd, rounding only at storage boundaries."""
    bf_input = provider != "embedding_backward_f32"
    bf_result = provider == "embedding_backward_bf16"
    symbol = "embedding_backward" if not bf_input else provider
    ids = np.array([2, 2, -1, 5, 2, 1], dtype="i4")
    context, vocab, width, stride = 5, 5, 17, 23
    dy = values(len(ids), stride, seed=8)
    dy[:, width:] = torch.nan
    src = stored(dy, bf_input)
    table, pos = values(vocab, stride), values(context, stride, seed=7)
    dt, dp = stored(table.clone(), bf_result), stored(pos.clone(), bf_result)
    for add_pos in (1, 0):
        invoke(engine, symbol, ids, len(ids), src, dt, dp, vocab, width, stride, context, add_pos)
        for t, idx in enumerate(ids[:context]):
            # The forward path sends out-of-range IDs to row zero.
            row = int(idx) if 0 <= idx < vocab else 0
            weight = table.detach().requires_grad_()
            bias = pos.detach().requires_grad_()
            out = weight[row, :width] + add_pos * bias[t, :width]
            out.backward(dy[t, :width])
            table = table + weight.grad
            pos = pos + bias.grad
            if bf_result:
                table, pos = table.bfloat16().float(), pos.bfloat16().float()
        np.testing.assert_array_equal(dt, stored(table, bf_result))
        np.testing.assert_array_equal(dp, stored(pos, bf_result))

    # Supply backing space even for the rejected geometries.
    for count, dim, pitch in ((0, width, stride), (vocab, width, width - 1)):
        invoke(engine, symbol, ids, len(ids), src, dt, dp, count, dim, pitch, context, 1)
        np.testing.assert_array_equal(dt, stored(table, bf_result))
        np.testing.assert_array_equal(dp, stored(pos, bf_result))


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
        y = x.relu().square()
        actual = torch.full_like(x, torch.nan)
        invoke(engine, "relu2_forward", x, actual, size(x.numel()))
        check(actual, y)
        y.backward(dy)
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
    expected = torch.stack(out)
    actual = torch.full_like(x, torch.nan)
    invoke(engine, f"moe_{op}_expert_forward_f32", x, ids, route, *weights, actual,
           3, 8, 11, 4, 2)
    check(actual, expected)
    expected.backward(dy)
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
    actual = torch.full_like(x, torch.nan)
    invoke(engine, "moe_swiglu_shared_forward_f32", x, routed, gate, up, down, actual, 3, 8, 11)
    check(actual, routed + branch)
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
    path = Path(mkdtemp(prefix=provider + "-", dir=root))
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


def test_generated_native_backward(tmp_path):
    for provider in NATIVE_NORM_PROVIDERS:
        test_native_norm(tmp_path, provider)
    for provider in NATIVE_MIXED_PROVIDERS:
        test_native_mixed(tmp_path, provider)
    for provider in NATIVE_EMBEDDING_PROVIDERS:
        test_native_embedding(tmp_path, provider)
    for provider in NATIVE_ROPE_PROVIDERS:
        test_native_rope(tmp_path, provider)
    for provider in NATIVE_SOFTMAX_PROVIDERS:
        test_native_softmax(tmp_path, provider)
    for provider in NATIVE_ATTENTION_PROVIDERS:
        test_native_attention(tmp_path, provider)
    for provider in NATIVE_INTEGER_NORM_PROVIDERS:
        test_native_integer_norm(tmp_path, provider)
    for provider in NATIVE_MLP_PROVIDERS:
        test_native_mlp(tmp_path, provider)


def invoke_backward(engine, provider, **buffers):
    path = Path(__file__).resolve().parents[1] / "version/v8/kernel_maps"
    spec = json.loads((path / f"{provider}.json").read_text())
    assert spec["modes"]["backward"] and not spec["modes"]["inference"]
    params = spec["call_abi"]["params"]
    assert set(buffers) == {p["name"] for p in params if p["source"] != "null"}
    args = [None if p["source"] == "null" else buffers[p["source"].split(":")[1]] for p in params]
    if isinstance(engine, Path):
        replay_backward(engine, spec, args)
    else:
        invoke(engine, spec["impl"]["function"], *args)
    return spec


ACTIVATIONS = [
    "relu_backward", "relu_backward_bf16", "sigmoid_backward", "sigmoid_backward_bf16",
    "gelu_backward_fast", "gelu_backward_fast_bf16",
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
        if "gelu_backward_fast" in provider:
            y = x * torch.sigmoid(1.702 * x)
        else:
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
    f"{op}_{q}_backward" for op in ("gemm", "gemv")
    for q in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q4_k", "f16")
]


@pytest.mark.parametrize("provider", FROZEN_GEMMS)
def test_frozen_gemm_vjp(engine, provider):
    from tests.test_v8_packed_lora_training import block, FORMATS

    op, quant = provider.removesuffix("_backward").split("_", 1)
    rng = np.random.default_rng(942)
    rows, channels, blocks = (1 if op == "gemv" else 3), 5, 3
    if quant == "f16":
        # Exercise vector lanes, the scalar tail and the smallest half subnormal.
        width, multiple = 37, 1
        packed = rng.standard_normal((channels, width)).astype(np.float16)
        packed[:, -1] = 0
        packed[0, -1] = 2.**-24
        weights = torch.from_numpy(packed.astype(np.float32))
    else:
        multiple = FORMATS[quant][1]
        width = blocks * multiple
        raw, logical = zip(*(block(quant, rng) for _ in range(channels * blocks)))
        packed = np.frombuffer(b"".join(raw), dtype=np.uint8).copy()
        weights = torch.tensor(np.stack(logical), dtype=torch.float32).reshape(channels, width)
    before = packed.tobytes()
    x = values(rows, width).requires_grad_()
    dy = values(rows, channels, seed=13)
    (x @ weights.T).backward(dy)
    guarded = torch.full((rows * width + 2,), torch.nan)
    dx = guarded[1:-1].view_as(x)
    dims = {"M": channels, "K": width}
    if op == "gemm":
        dims["N"] = rows
    spec = invoke_backward(engine, provider, dX=dx, W=packed, dY=dy, **dims)
    assert spec["shape_constraints"]["K_multiple"] == multiple
    assert spec["quant"]["weight"] == ("fp16" if quant == "f16" else quant)
    assert packed.tobytes() == before
    if quant == "f16":
        torch.testing.assert_close(dx[:, -1], x.grad[:, -1], atol=0, rtol=0)
    assert torch.isnan(guarded[[0, -1]]).all()
    check(dx, x.grad)
    if not isinstance(engine, Path):
        # Rejected shapes must leave the entire destination intact, even its first block.
        for invalid in ({"M": 0}, {"K": width - 1} if multiple > 1 else {"K": -1}):
            dx.fill_(13.)
            invoke_backward(engine, provider, dX=dx, W=packed, dY=dy, **(dims | invalid))
            assert (dx == 13.).all() and torch.isnan(guarded[[0, -1]]).all()
        invoke_backward(engine, provider, dX=dx, W=None, dY=dy, **dims)
        assert (dx == 13.).all()
        assert packed.tobytes() == before


@pytest.mark.parametrize("precision", ["f32", "bf16"])
def test_checked_training_activations(engine, precision):
    prefix = "ck_activation_train_" + precision
    x = values(3, 37) + .001
    x[0, :5] = torch.tensor([-10., -1., 0., 1., 10.])
    dy = values(3, 37, seed=92)
    n = size(x.numel())
    saved = np.empty(x.shape, dtype="i2")
    for kind, fn in enumerate((lambda t: t.relu().square(), F.silu, torch.tanh,
                               lambda t: F.gelu(t, approximate="tanh"), F.gelu), 1):
        y, dx = (torch.full_like(x, torch.nan) for _ in range(2))
        extra = [saved] if precision == "bf16" else []
        assert invoke(engine, prefix + "_forward", x, y, *extra, n, kind, status=True) == 0
        operand = x
        if extra:
            np.testing.assert_array_equal(saved, bf16_bits(x))
            operand = x.bfloat16().float()
        ref = operand.double().requires_grad_()
        expected = fn(ref)
        expected.backward(dy.double())
        check(y, expected.float())
        record = saved if extra else x
        assert invoke(engine, prefix + "_backward", record, dy, dx, n, kind, status=True) == 0
        check(dx, ref.grad.float())
        assert invoke(engine, prefix + "_backward", record, dy, dy, n, kind, status=True) < 0
        assert invoke(engine, prefix + "_forward", x, x, *extra, n, kind, status=True) < 0
    for bad_n, kind in ((0, 1), (2**63, 1), (111, 6)):
        assert invoke(engine, prefix + "_forward", x, y, *extra, size(bad_n), kind, status=True) < 0
    x[-1, -1] = torch.inf
    assert invoke(engine, prefix + "_forward", x, y, *extra, n, 1, status=True) < 0


def stored(t, bf):
    return bf16_bits(t.detach()) if bf else t.detach()


def check_storage(result, target):
    if isinstance(result, np.ndarray):
        actual = torch.from_numpy(result).view(torch.bfloat16).float()
        torch.testing.assert_close(actual, target, rtol=.004, atol=3e-6)
    else:
        check(result, target)


NATIVE_NORM_PROVIDERS = [
    "rmsnorm_backward_bf16", "layernorm_backward_kernel_bf16",
]


@pytest.mark.parametrize("provider", NATIVE_NORM_PROVIDERS)
def test_native_norm(engine, provider):
    rows, width = 3, 37
    x = values(rows, width).requires_grad_()
    dy = values(rows, width, seed=3)
    gamma = values(width, seed=2).requires_grad_()
    beta = values(width, seed=7).requires_grad_()
    dx = stored(torch.full_like(x, torch.nan), True)
    dg, db = torch.zeros_like(gamma), torch.zeros_like(beta)
    rms = provider.startswith("rms")
    centered = x if rms else x - x.mean(1, keepdim=True)
    inv = (centered.square().mean(1, keepdim=True) + 1e-5).rsqrt()
    y = centered * inv * gamma
    (y if rms else y + beta).backward(dy)
    if rms:
        args = dict(rstd_cache=inv)
        dg.fill_(torch.nan)
    else:
        args = dict(mean=x.mean(1), rstd=inv, d_beta=db)
        for name in ("d_output", "input", "d_input"):
            args["scratch_" + name] = torch.empty_like(x)
    invoke_backward(engine, provider, input=stored(x, True), d_output=stored(dy, True), gamma=gamma,
                    d_input=dx, d_gamma=dg, tokens=rows, d_model=width, aligned_embed_dim=width, **args)
    check_storage(dx, x.grad)
    check(dg, gamma.grad)
    if not rms:
        check(db, beta.grad)


NATIVE_MIXED_PROVIDERS = ["gemm_backward_bf16_mixed", "geglu_backward_bf16_mixed"]


@pytest.mark.parametrize("provider", NATIVE_MIXED_PROVIDERS)
def test_native_mixed(engine, provider):
    rows, width = 5, 37
    if provider.startswith("gemm"):
        x = values(rows, width).requires_grad_()
        w = values(7, width, seed=3).requires_grad_()
        b = values(7, seed=4).requires_grad_()
        dy = values(rows, 7, seed=5)
        F.linear(x, w, b).backward(dy)
        dx, dw, db = (torch.full_like(t, torch.nan) for t in (x, w, b))
        invoke_backward(engine, provider, input=stored(x, True), weight=stored(w, True),
                        d_output=bf16_bits(dy), d_input=dx, d_weight=dw, d_bias=db,
                        tokens=rows, in_dim=width, out_dim=7)
        check(dw, w.grad)
        check(db, b.grad)
    else:
        x = values(rows, 2*width).requires_grad_()
        a, b = x.chunk(2, dim=1)
        dy = values(rows, width, seed=5)
        (F.gelu(a, approximate="tanh") * b).backward(dy)
        dx = torch.full_like(x, torch.nan)
        invoke_backward(engine, provider, x=stored(x, True), d_out=bf16_bits(dy),
                        d_x=dx, tokens=rows, dim=width)
    check(dx, x.grad)


NATIVE_EMBEDDING_PROVIDERS = ["embedding_backward_bf16", "embedding_backward_bf16_mixed"]


@pytest.mark.parametrize("provider", NATIVE_EMBEDDING_PROVIDERS)
def test_native_embedding(engine, provider):
    ids = np.array([5, 1, 1, 4], dtype="i4")
    table = values(7, 19).requires_grad_()
    pos = values(4, 19, seed=3).requires_grad_()
    dy = values(4, 19, seed=4)
    (table[ids] + pos).backward(dy)
    bf = not provider.endswith("mixed")
    dt, dp = (stored(torch.zeros_like(t), bf) for t in (table, pos))
    invoke_backward(engine, provider, token_ids=ids, token_count=4, d_output=bf16_bits(dy),
                    d_token_embeddings=dt, d_pos_embeddings=dp, vocab_size=7,
                    embed_dim=19, aligned_embed_dim=19, context_window=4, add_pos=1)
    check_storage(dt, table.grad)
    check_storage(dp, pos.grad)


NATIVE_ROPE_PROVIDERS = ["rope_backward", "rope_backward_bf16", "rope_backward_qk_bf16"]


@pytest.mark.parametrize("provider", NATIVE_ROPE_PROVIDERS)
def test_native_rope(engine, provider):
    theta = values(8, 19)
    c, s = theta.cos(), theta.sin()
    bf, paired = "bf16" in provider, "_qk_" in provider
    args = dict(cos_cache=c, sin_cache=s, num_heads=4, num_tokens=5,
                head_dim=38, aligned_head_dim=38, pos_offset=3)
    expected = []
    if paired:
        args["num_kv_heads"] = 2
    for name, heads in ([("d_q", 4), ("d_k", 2)] if paired else [("d_x", 4)]):
        x = values(heads, 5, 38).requires_grad_()
        a, b = x.chunk(2, dim=-1)
        dy = values(heads, 5, 38, seed=heads)
        torch.cat((a*c[3:] - b*s[3:], b*c[3:] + a*s[3:]), dim=-1).backward(dy)
        src = name + "_out" if paired else "d_out"
        args[src] = stored(dy, bf)
        args[name] = stored(torch.full_like(x, torch.nan), bf)
        expected.append((args[name], x.grad))
        if bf:
            for key in (src, name):
                args["scratch_" + (key.replace("d_", "d", 1) if paired else key)] = torch.empty_like(x)
    invoke_backward(engine, provider, **args)
    for result, grad in expected:
        check_storage(result, grad)


NATIVE_SOFTMAX_PROVIDERS = ["backward_causal_softmax_head_major",
                                      "backward_causal_softmax_head_major_bf16"]


@pytest.mark.parametrize("provider", NATIVE_SOFTMAX_PROVIDERS)
def test_native_softmax(engine, provider):
    bf = "bf16" in provider
    x = values(2, 19, 19).requires_grad_()
    prob = x.masked_fill(torch.ones(19, 19, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    dy = values(*x.shape, seed=9)
    prob.backward(dy)
    target = x.grad
    args = {}
    if bf:
        # The VJP consumes the stored probabilities, including their rounding error.
        p = prob.detach().bfloat16().float()
        target = p * (dy - (p*dy).sum(-1, keepdim=True))
        args = dict(scratch_d_scores=torch.empty_like(x), scratch_weights=torch.empty_like(x))
    dx = stored(dy.clone(), bf)
    invoke_backward(engine, provider, d_scores=dx, weights=stored(prob, bf), num_heads=2,
                    num_tokens=19, aligned_context_window=19, **args)
    check_storage(dx, target)


NATIVE_ATTENTION_PROVIDERS = ["attention_backward_causal_head_major_gqa_bf16"]


@pytest.mark.parametrize("provider", NATIVE_ATTENTION_PROVIDERS)
def test_native_attention(engine, provider):
    q = values(4, 5, 16).requires_grad_()
    k = values(2, 5, 16, seed=2).requires_grad_()
    v = values(2, 5, 16, seed=3).requires_grad_()
    dy = values(4, 5, 16, seed=4)
    score = q @ k.repeat_interleave(2, dim=0).transpose(1, 2) / 4
    p = score.masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf).softmax(-1)
    (p @ v.repeat_interleave(2, dim=0)).backward(dy)
    args = {}
    for key, t in (("q", q), ("k", k), ("v", v)):
        args[key] = stored(t, True)
        args["d_" + key] = torch.full_like(t, torch.nan)
        args["scratch_" + key] = torch.empty_like(t)
    invoke_backward(engine, provider, d_output=bf16_bits(dy), attn_weights=p,
                    d_scores=torch.zeros_like(p), num_heads=4, num_kv_heads=2,
                    num_tokens=5, head_dim=16, aligned_head_dim=16, aligned_context_window=5,
                    scratch_d_output=torch.empty_like(q), **args)
    for key, t in (("q", q), ("k", k), ("v", v)):
        check(args["d_" + key], t.grad)


NATIVE_INTEGER_NORM_PROVIDERS = ["rmsnorm_backward_int4", "rmsnorm_backward_int8"]


@pytest.mark.parametrize("provider", NATIVE_INTEGER_NORM_PROVIDERS)
def test_native_integer_norm(engine, provider):
    bits = int(provider.rsplit("int", 1)[1])
    limit = 1 << (bits - 1)

    def pack(t):
        signed = t.detach().round().clamp(-limit, limit - 1).to(torch.int8).flatten().numpy()
        if bits == 8:
            return signed
        codes = np.pad(signed.astype("u1") & 15, (0, signed.size % 2))
        return codes[::2] | (codes[1::2] << 4)

    rows, width = 3, 19
    x = values(rows, width).round().requires_grad_()
    dy = values(rows, width, seed=3).round()
    for scale in (1., 256. if bits == 4 else 2.**34):
        gamma = (values(width, seed=2)*scale).requires_grad_()
        inv = (x.square().mean(1, keepdim=True) + 1e-5).rsqrt()
        (x * inv * gamma).backward(dy)
        dx = np.full_like(pack(x), 23)
        dg = torch.full_like(gamma, torch.nan)
        invoke_backward(engine, provider, input=pack(x), d_output=pack(dy), gamma=gamma,
                        rstd_cache=inv, d_input=dx, d_gamma=dg,
                        tokens=rows, d_model=width, aligned_embed_dim=width,
                        scratch_input=torch.empty_like(x), scratch_d_output=torch.empty_like(x),
                        scratch_d_input=torch.empty_like(x))
        check(dg, gamma.grad)
        np.testing.assert_array_equal(dx, pack(x.grad))
        x.grad = None


NATIVE_MLP_PROVIDERS = ["mlp_token_parallel_bf16_backward_mixed"]


@pytest.mark.parametrize("provider", NATIVE_MLP_PROVIDERS)
def test_native_mlp(engine, provider):
    rows, d = 3, 7
    h = 4 * d
    shapes = [(rows, d), (h, d), (h,), (d, h), (d,)]
    x, w1, b1, w2, b2 = [(values(*shape, seed=i) / 4).requires_grad_()
                         for i, shape in enumerate(shapes)]
    dy = values(rows, d, seed=8)
    hidden = F.gelu(F.linear(x, w1, b1), approximate="tanh")
    rounded = hidden.detach().bfloat16().float() + (hidden - hidden.detach())
    F.linear(rounded, w2, b2).backward(dy)
    inputs = dict(input=x, W_fc1=w1, b_fc1=b1, W_fc2=w2)
    args = {key: stored(t, True) for key, t in inputs.items()}
    activations = np.zeros((rows, h), dtype="i2")
    grads = {"d_" + key: torch.full_like(t, torch.nan)
             for key, t in dict(inputs, b_fc2=b2).items()}
    invoke_backward(engine, provider, **args, **grads, d_output=bf16_bits(dy),
                    T=rows, aligned_dim=d, num_threads=1, scratch_fc1_act_bf16=activations,
                    scratch_fc1_pre=torch.empty_like(hidden), scratch_d_fc1=torch.empty_like(hidden))
    np.testing.assert_array_equal(activations, bf16_bits(hidden.detach()))
    for key, t in dict(inputs, b_fc2=b2).items():
        check(grads["d_" + key], t.grad)


@pytest.mark.parametrize("family", ["unary", "binary"])
def test_storage_training(pointwise_runtime, family):
    runtime = pointwise_runtime
    prefix = f"ck_{family}_bf16_train_"
    binary = family == "binary"
    x, b = [values(3, 37, seed=i) + .003 for i in (1, 3)]
    dy = values(3, 37, seed=2)
    for kind in range(1, 6 if binary else 3):
        inputs = [x, b] if binary else [x]
        saved = [np.empty(x.shape, dtype="i2") for _ in inputs]
        packed, stage = [np.empty(x.shape, dtype="i2") for _ in range(2)]
        y = torch.full_like(x, torch.nan)
        tail = [size(x.numel()), kind]
        assert invoke(runtime, prefix + "forward", *inputs, y, *saved, packed, stage, *tail, status=True) == 0
        for src, bits in zip(inputs, saved, strict=True):
            np.testing.assert_array_equal(bits, bf16_bits(src))
        a, u = [t.bfloat16().float().requires_grad_() for t in (x, b)]
        if not binary:
            expected = a.relu().square() if kind == 1 else F.silu(a)
        elif kind <= 2:
            expected = a+u if kind == 1 else a*u
        else:
            gate = {3: torch.sigmoid, 4: F.silu, 5: lambda t: F.gelu(t, approximate="tanh")}[kind](a)
            expected = (gate.detach().bfloat16().float() + (gate - gate.detach())) * u
        expected.backward(dy)
        np.testing.assert_array_equal(packed, bf16_bits(expected.detach()))
        check(y, expected.detach().bfloat16().float())
        grads = [torch.full_like(x, torch.nan) for _ in inputs]
        assert invoke(runtime, prefix + "backward", *saved, dy, *grads, *tail, status=True) == 0
        check(grads[0], a.grad)
        if binary:
            check(grads[1], u.grad)
        assert invoke(runtime, prefix + "forward", *inputs, x, *saved, packed, stage, *tail, status=True) < 0
        assert invoke(runtime, prefix + "backward", *saved, dy, *grads, size(0), kind, status=True) < 0
