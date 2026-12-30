"""Independent autograd references for generated training compositions."""
import torch


def attention(p):
    x = p["features"] @ p["up"].T
    q, k, v = [(x @ p[n].T).reshape(4, 2, 2).transpose(0, 1)
               for n in ("query", "key", "value")]
    weights = torch.softmax(q @ k.transpose(-1, -2) / (2**.5), -1)
    y = (weights @ v).transpose(0, 1).reshape(4, 4)
    return (x + y) @ p["score"].T


def pooling(p, spans, counts):
    x = p["features"] @ p["up"].T
    options = torch.nn.functional.gelu(torch.stack([x[a:b].mean(0) for a, b in spans]))
    result = []
    start = 0
    for q, n in enumerate(counts):
        group = options[start:start + n]
        prob = torch.softmax(group @ x[q] / 2, dim=0)
        result.append((prob[:, None] * group).sum(0))
        start += n
    return torch.stack(result) @ p["bridge"].T @ p["score"].T
