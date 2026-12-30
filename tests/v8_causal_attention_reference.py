"""Independent causal GQA references shared by native and lowered tests."""
import numpy as np
import torch


def f16kv_reference(q, keys, vals):
    # Prefix maxima give the rescaling coefficients independently of the
    # kernel's running softmax. Round each value update to FP16.
    scores = (q[:, None] * keys).sum(-1, keepdim=True) / q.shape[-1]**.5
    peaks = scores.cummax(1).values
    weights = (scores - peaks).exp()
    acc = vals[:, 0]
    for i in range(1, keys.shape[1]):
        acc = (acc * (peaks[:, i - 1] - peaks[:, i]).exp()).half().float()
        acc = (acc + weights[:, i] * vals[:, i]).half().float()
    return acc / (scores - peaks[:, -1:]).exp().sum(1)


def causal_reference(q, k, v, dim, *, prescale=False, rounded=False):
    h, t, _ = q.shape
    g = k.shape[0]
    query = torch.from_numpy(q[:, :, :dim])
    keys, values = [torch.from_numpy(x[:, :t, :dim]).half().float().repeat_interleave(h // g, 0)
                    for x in (k, v)]
    if rounded:
        query = query.half().float()
        return torch.stack([
            f16kv_reference(query[:, i], keys[:, :i + 1], values[:, :i + 1])
            for i in range(t)
        ], dim=1).numpy()
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    scale = np.float32(1) / np.sqrt(np.float32(dim))
    scores = (query * scale) @ keys.transpose(1, 2) if prescale else (query @ keys.transpose(1, 2)) * scale
    return (scores.masked_fill(mask, -torch.inf).softmax(-1) @ values).numpy()
