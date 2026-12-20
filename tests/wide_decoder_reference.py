"""Independent PyTorch operation replay with recorded inputs or propagated activations."""

import numpy as np
import torch
from version.v8.scripts.xray_numerical_parity_v8 import _metrics


def bf(x):
    return x.bfloat16().float()


def rms(x, g):
    return bf(x * torch.rsqrt(x.square().mean(-1, True) + 1e-5) * g)


def relu(x):
    return bf(bf(16 * (x / 16).tanh()).relu().square())


def unpack(w, s, r, c):
    palette = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    bits = torch.stack([w & 15, w >> 4], -1).long().reshape(-1, 32)
    return (palette[bits] * torch.exp2(s.reshape(-1, 1).float() - 127)).reshape(r, c)


def ordered_logits(x, rows):
    """Eight FP32 lanes and adjacent pair reductions from bf16_logits_checked."""
    columns = x.reshape(-1, 8)
    result = []
    for block in rows.split(4096):
        products = block.float().reshape(len(block), -1, 8) * columns
        lanes = torch.zeros(len(block), 8)
        for group in products.unbind(1):
            lanes.add_(group)
        for _ in range(3):
            lanes = lanes[:, ::2] + lanes[:, 1::2]
        result.append(lanes[:, 0])
    return torch.cat(result)


def expected(op, x, w):
    if op == "bf16_token_lookup":
        return w[0][x[0].item()].float()
    if op == "wide_read_rms":
        return rms(w[0].sigmoid() @ x[0], w[1])
    if op == "wide_write":
        return x[0] * (1 - 0.1 * (-w[1]).sigmoid()[:, None]) + x[1] * 2 * w[0].sigmoid()[:, None]
    if op == "bf16_matvec":
        return bf(x[0] @ w[0].float().T)
    if op == "bf16_logits":
        # Bound temporary storage for the vocabulary projection.
        return torch.cat([x[0] @ rows.float().T for rows in w[0].split(4096)], -1)
    if op == "rms_bf16_weight":
        return rms(x[0], w[0])
    if op == "clamped_relu2":
        return relu(x[0])
    if op == "residual_add_bf16":
        return bf(x[0] + x[1])
    if op == "pair_concat":
        return torch.cat(x, -1)
    if op == "causal_silu_step":
        buf = torch.cat((x[1], x[0].T), 1)
        return bf(torch.nn.functional.silu((buf * w[0]).sum(-1))), buf[:, 1:]
    if op == "multi_delta_step":
        q, k, v, b, d, z, state = x
        h = d.numel()
        state = state.reshape(h, q.numel() // h, -1)
        alpha = (-w[0].exp() * torch.nn.functional.softplus(d.flatten() + w[1])).exp()
        state = state * alpha[:, None, None]
        normalize = lambda y: y / (y.square().sum(-1, True) + 1e-6).sqrt()
        k = normalize(k.reshape(h, b.numel() // h, -1))
        v = v.reshape(h, b.numel() // h, -1)
        for i, strength in enumerate(b.reshape(h, -1).sigmoid().T):
            key = k[:, i]
            residual = v[:, i] - torch.einsum("hk,hkv->hv", key, state)
            state += torch.einsum("hk,hv,h->hkv", key, residual, strength)
        out = torch.einsum("hk,hkv->hv", normalize(q.reshape(h, -1)), state) / state.shape[1] ** 0.5
        return rms(bf(out) * torch.nn.functional.silu(z.view_as(out)), w[2].view_as(out)), state
    if op == "causal_mqa_step":
        q, k, v, cache, pos = x
        t = pos.item()
        cache = cache.clone()
        cache[t] = torch.cat((k, v), 1)
        keys, values = cache[: t + 1].chunk(2, 1)
        a = (q.reshape(-1, k.numel()) @ keys.T / k.numel() ** 0.5).softmax(-1)
        return bf(a @ values), cache
    if op == "sigmoid_topk_router":
        s = x[0].sigmoid()
        ids = (s + w[0]).argsort(descending=True, stable=True)[:, : x[1]]
        selected = s.gather(1, ids)
        return ids, selected / selected.sum() * 3.16
    if op == "latent_mxfp4":
        latent, ids, weights = x
        k = latent.numel()
        inner = w[0].shape[1] * 2 // k
        accum = torch.zeros_like(latent)
        for e, scale in zip(ids.flatten(), weights.flatten()):
            a, b, c, d = (t[e] for t in w)
            hidden = relu(bf(latent @ unpack(a, b, inner, k).T))
            accum += (hidden @ unpack(c, d, k, inner).T) * scale
        return bf(accum)
    raise ValueError(op)


def compare(seq, memory, arena, *, propagate=False, state=None, capture=None, route=None):
    """With state, carry the independent replay across steps, never the native cache."""
    if state is not None and not propagate:
        raise ValueError("persistent reference state requires propagation")
    regions = {i["name"]: i for i in memory["activations"]["buffers"] + memory["weights"]["entries"]}

    def get(name, shape):
        item = regions[name]
        dtype = {"bf16": "H", "i8": "B", "fp32": "f", "f32": "f", "i32": "i"}[item["dtype"].lower()]
        x = torch.from_numpy(np.ndarray(shape, dtype, buffer=arena, offset=item["abs_offset"]))
        return x.view(torch.bfloat16) if dtype == "H" else x

    report = {}
    propagated = {}
    if state is not None:
        if state and state.keys() != seq.states.keys():
            raise ValueError("incomplete reference state")
        for key in seq.states:
            propagated["external:" + key] = state[key] if state else torch.zeros(
                seq.graph.buffers[key]["shape"], dtype=torch.float32)
    for node in seq.graph.ops:
        op = node["op"].removesuffix("_checked")

        def activation(name):
            key = name.removeprefix("external:")
            return get(key, seq.graph.buffers[key]["shape"])

        inputs = [propagated[n] if n in propagated else activation(n) for n in node["graph_slots"]["inputs"].values()]
        weights = [get(n, seq.graph.weights[n][0]) for n in node.get("weight_refs", {}).values()]
        if op not in ("bf16_logits", "bf16_matvec", "bf16_token_lookup", "latent_mxfp4"):
            weights = [t.float() for t in weights]
        if op == "sigmoid_topk_router":
            inputs.append(node["params"]["K"])
        if state is not None and op == "bf16_logits":
            # No later operation consumes the vocabulary scores.
            if capture is None:
                continue
            refs = ordered_logits(inputs[0], weights[0])
        else:
            refs = expected(op, inputs, weights)
        if not isinstance(refs, tuple):
            refs = (refs,)
        for name, ref in zip(node["graph_slots"]["outputs"].values(), refs, strict=True):
            result = activation(name)
            if op == "bf16_token_lookup":
                ref = ref.expand_as(result)
            ref = ref.reshape(result.shape)
            if route is not None and op == "sigmoid_topk_router" and name == node["graph_slots"]["outputs"]["indices"]:
                route(name, result, ref)
            if propagate:
                propagated[name] = ref
            if state is not None:
                if capture is not None:
                    capture(name, result, ref)
                continue
            report[name] = _metrics(ref.numpy(), result.numpy(), ["row", "channel"])
            if name == seq.values["predictions"]:
                report[name].update(reference_token=ref.argmax().item(),generated_token=result.argmax().item())
    if state is not None:
        state.update({old: propagated[new] for old, new in seq.states.items()})
    return report


def replay_checked_sequence(folder, seq, ir, tokens, observe, *, route=None):
    """Compare trusted generated steps against independent PyTorch state."""
    import ctypes
    import mmap

    memory = ir["memory"]
    size = memory["arena"]["total_size"]
    regions = {b["name"]: b for b in memory["activations"]["buffers"]}
    entry = seq.graph.circuit["native_entry"]["function"]
    fn = getattr(ctypes.CDLL(str((folder / "generated.so").resolve())), entry)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    state = {}
    with (folder / "arena.bin").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as arena:
        if len(arena) != size:
            raise ValueError("incorrect arena size")
        address = ctypes.addressof(ctypes.c_uint8.from_buffer(arena))
        start = memory["arena"]["activations_base"]
        ctypes.memset(address + start, 0, size - start)
        with torch.inference_mode():
            for pos, token in enumerate(tokens):
                if pos >= seq.d["context"] or type(token) is not int or not 0 <= token < seq.d["vocab"]:
                    raise ValueError("invalid capture token or position")
                for key, value in (("token", token), ("position", pos)):
                    ctypes.c_int32.from_address(address + regions[key]["abs_offset"]).value = value
                if fn(address, size):
                    raise ValueError(f"generated step failed at position {pos}")
                compare(seq, memory, arena, propagate=True, state=state,
                        capture=observe if pos == len(tokens) - 1 else None, route=route)
                for old, new in seq.states.items():
                    a, b = regions[old], regions[new]
                    ctypes.memmove(address + a["abs_offset"], address + b["abs_offset"], a["size"])
