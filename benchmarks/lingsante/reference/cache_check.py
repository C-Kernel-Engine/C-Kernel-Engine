"""Compare real-weight streaming against a separate short-sequence implementation."""

import torch
import torch.nn.functional as F

from fp8_reference import Checkpoint, kda, mla, restore


def reference(x, w, layer):
    def linear(name, x=x):
        return F.linear(x, w["attention." + name])

    def rms(x, name):
        return F.rms_norm(x, (x.size(-1),), w["attention." + name], 1e-6)

    if layer == 0:

        def conv(p):
            z = linear(p + "_proj").T[None]
            z = F.conv1d(F.pad(z, (3, 0)), w["attention." + p + "_conv1d"], groups=8192)
            return F.silu(z[0].T).view(-1, 64, 128)

        q, k, v = map(conv, "qkv")
        q, k = [
            z / (z.norm(dim=-1, keepdim=True).square() + 1e-6).sqrt() for z in (q, k)
        ]
        gate = (linear("f_proj") + w["attention.dt_bias"]).view(-1, 64, 128)
        decay = (-5 * (gate * w["attention.A_log"].exp()[:, None]).sigmoid()).exp()
        beta = linear("b_proj").sigmoid()
        memory = x.new_zeros(64, 128, 128)
        values = []
        for t in range(len(x)):
            memory = memory * decay[t, :, None, :]
            pred = memory @ k[t, :, :, None]
            diff = (v[t] - pred.squeeze(-1)) * beta[t, :, None]
            memory = memory + diff[:, :, None] @ k[t, :, None, :]
            values.append((memory @ q[t, :, :, None]).squeeze(-1) / 128**0.5)
        z = rms(torch.stack(values), "o_norm").flatten(1)
        return linear("o_proj", z * linear("g_proj").sigmoid())
    q = linear("q_b_proj", rms(linear("q_a_proj"), "q_a_layernorm")).view(-1, 64, 192)
    kv = linear("kv_a_proj_with_mqa")
    k, v = (
        linear("kv_b_proj", rms(kv[:, :512], "kv_a_layernorm"))
        .view(-1, 64, 256)
        .chunk(2, -1)
    )
    angle = torch.outer(
        torch.arange(len(x), dtype=x.dtype),
        6000000 ** (-torch.arange(32, dtype=x.dtype) / 32),
    )

    def rotate(z):
        z = torch.view_as_complex(z.contiguous().reshape(len(x), -1, 32, 2))
        return torch.view_as_real(
            z * torch.polar(torch.ones_like(angle), angle)[:, None]
        ).flatten(-2)

    q = torch.cat([q[:, :, :128], rotate(q[:, :, 128:])], dim=-1)
    k = torch.cat([k, rotate(kv[:, 512:]).expand(-1, 64, -1)], dim=-1)
    z = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True
    )
    return linear(
        "dense", (z.transpose(0, 1) * linear("g_proj").sigmoid()[:, :, None]).flatten(1)
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(123)
    cp = Checkpoint()
    for layer, fn in [(0, kda), (7, mla)]:
        weights = restore(
            cp.load(cp.prefetch([(layer, None)])), f"model.layers.{layer}."
        )
        x = torch.randn(4, 4096) * weights["input_layernorm"]
        state = {}
        actual = torch.cat([fn(z, weights, state) for z in x.split([2, 1, 1])])
        expected = reference(
            x.double(),
            {k: v.double() for k, v in weights.items() if k.startswith("attention.")},
            layer,
        )
        rel = (actual - expected).norm() / expected.norm()
        print(layer, rel.item())
        if not rel < 1e-4:
            raise ValueError(layer)
        del weights
