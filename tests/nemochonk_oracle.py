"""Independent CPU oracle on synthetic normalized shortcut inputs."""

import numpy as np
from version.v8.scripts.xray_numerical_parity_v8 import _metrics


def compare_router(runtime, weights, rows):
    import torch

    fn, arena, view, _ = runtime
    hidden = np.random.default_rng(1706).standard_normal((rows, 3072), dtype=np.float32)
    x = torch.from_numpy(hidden).bfloat16().float()
    view("hidden")[:] = x.numpy()
    if fn(arena, len(arena)):
        raise RuntimeError("generated entry rejected router inputs")
    logits = torch.nn.functional.linear(x, torch.from_numpy(weights["gate.weight"]))
    scores = logits.sigmoid()
    ids = (scores + torch.from_numpy(weights["router_biases"])).topk(10, dim=-1).indices
    selected = scores.gather(1, ids)
    oracle = selected / selected.sum(dim=1, keepdim=True) * 3.16
    result = {}
    for name, ref, dtype, atol in [
        ("logits", logits, np.float32, 2e-5),
        ("indices", ids, np.int32, 0),
        ("route_weights", oracle, np.float32, 2e-6),
    ]:
        actual = view(name, dtype)
        result[name] = _metrics(ref.numpy(), actual, ["token", "channel"])
        np.testing.assert_allclose(actual, ref.numpy(), atol=atol, rtol=0, err_msg=name, equal_nan=False)
    result["matching_ids"] = result["indices"]["exact_elements"]
    return result
