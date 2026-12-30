"""Independent attention references for the generated and native video tests."""

import numpy as np


def additive_attention(q, k, v, bias):
    logits = np.einsum("ihd,jhd->ijh", q, k) + bias
    p = np.exp(logits - logits.max(1, keepdims=True))
    return np.einsum("ijh,jhd->ihd", p / p.sum(1, keepdims=True), v)


def scaled_attention(q, k, v):
    logits = np.einsum("qhd,khd->hqk", q, k, dtype=np.float64) / 4
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", probs, v)
