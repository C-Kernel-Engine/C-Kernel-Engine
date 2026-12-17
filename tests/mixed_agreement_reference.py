"""Separate numerical oracle for one complete CKE gradient snapshot."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def verify(folder):
    torch.set_num_threads(1)
    with np.load(folder / "first.npz") as data:
        x = torch.tensor(data["embedding"], dtype=torch.float64)
        label = int(data["label"])
        params = {
            k: torch.tensor(data[k], dtype=torch.float64, requires_grad=True)
            for k in data
            if k not in ("embedding", "label", "scores", "loss")
        }
        scores, loss = data["scores"], data["loss"]

    def fc(x, name):
        return F.linear(x, params[name + ".weight"], params.get(name + ".bias"))

    def norm(x, name):
        return F.rms_norm(x, (16,), params[name + ".weight"], eps=1e-6)

    def rope(x):
        theta = torch.arange(7)[:, None, None] * torch.tensor([1.0, 0.001], dtype=torch.float64)
        a, b = x.chunk(2, -1)
        return torch.cat([a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()], -1)

    for idx in (0, 1, 2, 3, 3):
        key = f"model.layers.{idx}."
        y = norm(x, key + "input_layernorm")
        q, k, v = [fc(y, key + "self_attn." + z + "_proj").reshape(7, -1, 4) for z in "qkv"]
        if idx == 1:
            decay = torch.sigmoid(-fc(y, key + "g"))
            beta = torch.sigmoid(fc(y, key + "beta"))
            q, k = [z / (z.square().sum(-1, keepdim=True) + 1e-6).sqrt() for z in (q, k)]
            state = torch.zeros((4, 4, 4), dtype=torch.float64)
            values = []
            for t in range(7):
                state = state * decay[t, :, None, None]
                error = v[t] - torch.einsum("hi,hij->hj", k[t], state)
                state = state + torch.einsum("hi,hj->hij", k[t], error * beta[t, :, None])
                values.append(torch.einsum("hi,hij->hj", q[t], state) / 2)
            mixed = torch.stack(values)
        else:
            reps = 2 if idx == 0 else 1
            q = rope(q).transpose(0, 1)
            k = rope(k).transpose(0, 1).repeat_interleave(reps, dim=0)
            v = v.transpose(0, 1).repeat_interleave(reps, dim=0)
            mask = torch.ones(7, 7, dtype=torch.bool).tril()
            if idx == 2:
                mask = mask.triu(-2)
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(0, 1)
        x = x + fc(mixed.reshape(7, 16), key + "self_attn.o_proj")
        y = norm(x, key + "post_attention_layernorm")
        x = x + fc(
            F.silu(fc(y, key + "mlp.gate_proj")) * fc(y, key + "mlp.up_proj"), key + "mlp.down_proj"
        )
    prediction = fc(norm(x, "model.norm"), "readout")[-1]
    reference = F.cross_entropy(prediction, torch.tensor(label))
    reference.backward()
    np.testing.assert_allclose(scores, prediction.detach().numpy(), atol=3e-6, rtol=1e-5)
    np.testing.assert_allclose(loss, reference.item(), atol=3e-6, rtol=1e-5)
    errors = {}
    with np.load(folder / "gradient.npz") as gradients:
        if set(gradients) != set(params):
            raise ValueError("parameter set mismatch")
        for k, w in params.items():
            grad = w.grad.numpy()
            errors[k] = float(np.max(abs(grad - gradients[k])))
            np.testing.assert_allclose(gradients[k], grad, atol=3e-6, rtol=1e-5, err_msg=k)
    return dict(
        max_gradient_error=max(errors.values()),
        tensors=len(errors),
        elements=sum(x.numel() for x in params.values()),
        errors=errors,
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]))))
