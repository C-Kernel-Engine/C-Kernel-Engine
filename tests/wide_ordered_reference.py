"""Independent FP32 arithmetic for the checked PyTorch replay.

Only the verification process uses these routines. Reductions follow the
declared order even when the host BLAS would choose a different tree.
"""
import ctypes
import os
import numpy as np
import torch

accelerator = None
if os.environ.get("CK_XRAY_COMPILE_ORACLE") == "1":
    from tests import wide_reference_accel as accelerator



def serial(x, dim=-1, keepdim=False):
    a = x.numpy()
    y = np.add.accumulate(a, axis=dim, dtype=np.float32)
    return torch.as_tensor(y.take([-1] if keepdim else -1, axis=dim))


def unary(x, name):
    # PyTorch vector functions can differ by one ULP from scalar libm.
    if accelerator is not None:
        return torch.from_numpy(getattr(accelerator, name)(x.numpy()))
    fn = getattr(ctypes.CDLL(None), name)
    fn.restype = ctypes.c_float
    fn.argtypes = [ctypes.c_float]
    values = np.fromiter(map(fn, x.reshape(-1).tolist()), np.float32, count=x.numel())
    return torch.from_numpy(values).reshape(x.shape)


def sigmoid(x):
    return (1 + unary(-x, "expf")).reciprocal()


def bf(x):
    return x.bfloat16().float()


def ordered_sqrt(x):
    # Some PyTorch CPU vector paths differ from correctly rounded sqrtf
    # by one ULP. Preserve the specified FP32 boundary before reciprocal.
    return torch.from_numpy(np.sqrt(x.numpy(), dtype=np.float32))


def rms(x, g):
    squares = serial(x.square(), keepdim=True)
    scale = ordered_sqrt(squares / x.shape[-1] + 1e-5).reciprocal()
    return bf(x * scale * g)


def delta_step(x, w):
    q, k, v, beta, decay, gate, state = x
    h = decay.numel()
    state = state.reshape(h, q.numel() // h, -1)
    dt = decay.flatten() + w[1].flatten()
    softplus = dt.relu() + unary(unary(-dt.abs(), "expf"), "log1pf")
    alpha = unary(-unary(w[0].flatten(), "expf") * softplus, "expf")
    state = state * alpha[:, None, None]
    keys = k.reshape(h, -1, state.size(1))
    values = v.reshape(h, -1, state.size(2))
    strengths = sigmoid(beta.reshape(h, -1))
    for i in range(keys.size(1)):
        key = keys[:, i]
        scale = (serial(key.square(), keepdim=True) + 1e-6).sqrt().reciprocal()
        u = (key * scale).unsqueeze(-1)
        residual = values[:, i] - serial(u * state, dim=1)
        state += u * (strengths[:, i:i+1] * residual).unsqueeze(1)
    q = q.reshape(h, -1)
    scale = ((serial(q.square(), keepdim=True) + 1e-6) * q.size(1)).sqrt().reciprocal()
    out = serial((q * scale).unsqueeze(-1) * state, dim=1)
    gate = gate.view_as(out)
    return rms(bf(out) * (gate * sigmoid(gate)), w[2].view_as(out)), state


def attention(x):
    q, k, v, cache, pos = x
    t = pos.item()
    cache = cache.clone()
    cache[t] = torch.cat((k, v), 1)
    keys, values = cache[:t+1].chunk(2, 1)
    q = q.reshape(-1, k.numel())
    if accelerator is None:
        scores = torch.stack([serial(head * keys) for head in q])
    else:
        scores = torch.from_numpy(accelerator.attention_scores(q.numpy(), keys.numpy()))
    scores = scores / k.numel() ** 0.5
    weights = unary(scores - scores.amax(-1, keepdim=True), "expf")
    if accelerator is None:
        numerator = torch.stack([serial(head[:, None] * values, 0) for head in weights])
    else:
        numerator = torch.from_numpy(accelerator.attention_values(weights.numpy(), values.numpy()))
    return bf(numerator / serial(weights, keepdim=True)), cache
