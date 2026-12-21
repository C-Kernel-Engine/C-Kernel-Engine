"""Independent PyTorch operation replay with recorded inputs or propagated activations."""

import numpy as np
import torch
from version.v8.scripts.xray_numerical_parity_v8 import _metrics


from tests.wide_ordered_reference import accelerator, attention, bf, delta_step, rms, serial, sigmoid, unary


def relu(x):
    return bf(bf(16 * unary(x / 16, "tanhf")).relu().square())


def unpack(w, s, r, c):
    palette = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    bits = torch.stack([w & 15, w >> 4], -1).long().reshape(-1, 32)
    return (palette[bits] * torch.exp2(s.reshape(-1, 1).float() - 127)).reshape(r, c)


def ordered_logits(x, rows):
    """Eight FP32 lanes and adjacent pair reductions from bf16_logits_checked."""
    if accelerator is not None:
        matrix = rows.view(torch.uint16).numpy()
        return torch.from_numpy(accelerator.lanes(x.flatten().numpy(), matrix))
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


def mx_projection(x, data, scales, rows, columns):
    # Scale each group after its left-to-right reduction, then add groups.
    if accelerator is not None:
        return torch.from_numpy(accelerator.mx(
            x.flatten().numpy(), data.flatten().numpy(), scales.flatten().numpy(), rows))
    values = unpack(data, torch.full_like(scales, 127), rows, columns)
    dots = serial((values * x).reshape(rows, -1, 32))
    return serial(torch.ldexp(dots, scales.reshape_as(dots).int() - 127))


def expected(op, x, w):
    if op == "bf16_affine":
        return bf(ordered_logits(x[0], w[0]) + w[1].float())
    if op in ("yarn_qkv", "sink_gqa_step", "selected_softmax", "plain_gqa_step", "split_rope_pack", "partial_interleaved_rope", "mla_yarn_step", "full_softmax_topk"):
        params = x.pop()
    if op == "rms_prefix":
        from tests.wide_ordered_reference import ordered_sqrt
        prefix = x[0][:, :w[0].numel()]
        scale = ordered_sqrt(serial(prefix.square(), keepdim=True) / prefix.shape[-1] + 1e-6)
        return bf(bf(prefix * scale.reciprocal()) * w[0])
    if op == "full_softmax_topk":
        ids = x[0].argsort(descending=True, stable=True)[:, :params["A"]]
        exps = unary(x[0] - x[0].amax(), "expf")
        return ids, (exps / serial(exps)).gather(1, ids)
    if op == "routed_bf16_swiglu":
        row, ids, routes = x
        k = row.numel()
        total = torch.zeros(k)
        for i, route in zip(ids.flatten().tolist(), routes.flatten(), strict=True):
            gate, up, down = [weight[i] for weight in w]
            g = bf(ordered_logits(row, gate.reshape(-1, k)))
            val = bf(ordered_logits(row, up.reshape(-1, k)))
            act = bf(bf(g * sigmoid(g)) * val)
            total += route * bf(ordered_logits(act, down.reshape(k, -1)))
        return bf(total)
    if op == "mla_yarn_step":
        import math
        raw, latent, expanded, previous, position = x
        h, n, d, v, t = (params[key] for key in "HNDVT")
        base, factor, initial = (params[key] for key in "BFS")
        cache = previous.clone().view(2,h,t,n+d)
        pos = position.item()
        j = torch.arange(d // 2, dtype=torch.float32)
        low, high = [d/2*math.log(initial/(rot*math.tau))/math.log(base) for rot in (32,1)]
        low, high = max(0,math.floor(low)), min(d-1,math.ceil(high))
        weight = 1 - ((j-low)/(high-low)).clamp(0,1)
        freq = base ** (2*j/d)
        angle = pos * ((1-weight)/(factor*freq) + weight/freq)
        c, s = bf(torch.cos(angle)), bf(torch.sin(angle))
        def rotate(a):
            even, odd = a[:,::2], a[:,1::2]
            return bf(torch.cat([bf(even*c)-bf(odd*s), bf(odd*c)+bf(even*s)],1))
        raw = raw.reshape(h,n+d)
        query = torch.cat([raw[:,:n], rotate(raw[:,n:])],1)
        kv = expanded.reshape(h,n+v)
        cache[0,:,pos,:n] = kv[:,:n]
        cache[0,:,pos,n:] = rotate(latent[:,-d:])
        cache[1,:,pos,:v] = kv[:,n:]
        keys, values = cache[:,:,:pos+1]
        scale = (1+.0707*math.log(factor))**2/math.sqrt(n+d)
        scores = bf(bf(serial(keys * query[:,None]))*scale)
        exps = unary(scores - scores.amax(1,keepdim=True), "expf")
        weights = bf(exps * serial(exps,keepdim=True).reciprocal())
        return bf(serial(values[:,:,:v]*weights[:,:,None],1)), cache
    if op == "rms_then_scale":
        from tests.wide_ordered_reference import ordered_sqrt
        rows = x[0].reshape(-1, w[0].numel())
        factor = ordered_sqrt(serial(rows.square(), keepdim=True) / rows.shape[1] + 1e-5).reciprocal()
        return bf(bf(rows * factor) * w[0])
    if op == "bf16_swiglu":
        return bf(bf(x[0] * sigmoid(x[0])) * x[1])
    if op == "gated_fir":
        b, c, row = x[0].chunk(3, -1)
        state = torch.cat((x[1][1:], bf(b*row)), 0)
        filtered = bf(serial(state.T * w[0]))
        return bf(c*filtered), state
    if op == "packed_swiglu":
        gate, up = x[0].chunk(2, dim=-1)
        return bf(bf(gate * sigmoid(gate)) * up)
    if op == "partial_interleaved_rope":
        q, k, v, pos = x
        d, f = params["D"], params["F"]
        rows = torch.cat((q, k), -1).view(-1, d)
        angles = pos.item() / (params["B"] ** (torch.arange(0, f, 2).float() / f))
        cos, sin = bf(torch.cos(angles)), bf(torch.sin(angles))
        a, b = rows[:, :f:2], rows[:, 1:f:2]
        rotated = torch.stack((bf(bf(a*cos)-bf(b*sin)), bf(bf(a*sin)+bf(b*cos))), -1)
        packed = torch.cat((rotated.flatten(1), rows[:, f:]), -1)
        return torch.cat((packed.reshape(1, -1), v), -1)
    if op == "split_rope_pack":
        q, k, v, pos = x
        d = q.shape[-1]
        angles = pos.item() / (params["B"] ** (torch.arange(0,d,2).float() / d))
        cos, sin = bf(torch.cos(angles)), bf(torch.sin(angles))
        a, b = torch.cat([q,k], dim=0).chunk(2,-1)
        keys = torch.cat([bf(bf(a*cos) - bf(b*sin)),bf(bf(b*cos) + bf(a*sin))], dim=1)
        return torch.cat([keys.reshape(1,-1),v], dim=1)
    if op == "yarn_qkv":
        import math
        width, offset = params["D"], params["Q"] + params["C"] // 2
        half, factor = width // 2, params["F"]
        j = torch.arange(half, dtype=torch.float32)
        freq = params["B"] ** (j / half)
        low, high = [half * math.log(params["S"] / (beta * math.tau)) / math.log(params["B"])
                     for beta in (32, 1)]
        ramp = ((j - low) / (high - low)).clamp(0, 1)
        angle = x[1].item() * (ramp / (factor * freq) + (1 - ramp) / freq)
        c, s = [bf(fn(angle) * (1 + .1 * math.log(factor))) for fn in (torch.cos, torch.sin)]
        a, b = x[0][:, :offset].reshape(-1, width).chunk(2, 1)
        rotated = torch.cat((bf(bf(a*c) - bf(b*s)), bf(bf(b*c) + bf(a*s))), 1)
        return torch.cat((rotated.reshape(1, -1), x[0][:, offset:]), 1)
    if op in ("sink_gqa_step", "plain_gqa_step"):
        q, kv = x[0].split([params["Q"], params["C"]], 1)
        cache, pos = x[1].clone(), x[2].item()
        cache[pos] = kv
        d, heads = params["D"], params["H"]
        active = cache[max(0, pos + 1 - params.get("W",params["T"])):pos + 1]
        keys, values = [v.reshape(len(active), -1, d).repeat_interleave(
            heads * d // v.shape[-1], dim=1) for v in active.chunk(2, 1)]
        scores = bf(bf(serial(keys * q.reshape(heads, d))) * (d ** -.5))
        if op == "sink_gqa_step":
            scores = torch.cat([scores, w[0].float()], 0)
        exps = unary(scores - scores.amax(dim=0), "expf")
        probs = bf(exps / serial(exps, 0))
        return bf(serial(values * probs[:len(active), :, None], 0)), cache
    if op == "selected_softmax":
        ids = x[0].argsort(descending=True, stable=True)[:, :params["A"]]
        scores = x[0].gather(1, ids)
        exps = unary(scores - scores.amax(), "expf")
        return ids, bf(exps / serial(exps))
    if op == "routed_mxfp4_swiglu":
        hidden, ids, weights = x
        k, inner = hidden.numel(), w[2].shape[-1] // 2
        accum = torch.zeros(k)
        for i, route in zip(ids.flatten().tolist(), weights.flatten(), strict=True):
            a, b, bias, c, d, out = [t[i] for t in w]
            pair = bf(bf(mx_projection(hidden, a, b, 2*inner, k)) + bias.float())
            gate = pair[::2].clamp(max=7)
            linear = pair[1::2].clamp(-7, 7)
            act = bf(bf(gate * bf(sigmoid(bf(1.702 * gate)))) * bf(linear + 1))
            accum += route * bf(bf(mx_projection(act, c, d, k, inner)) + out.float())
        return bf(accum)
    if op == "bf16_token_lookup":
        return w[0][x[0].item()].float()
    if op == "wide_read_rms":
        return rms(serial(sigmoid(w[0]).reshape(-1, 1) * x[0], 0), w[1])
    if op == "wide_write":
        return x[0] * (1 - 0.1 * sigmoid(-w[1])[:, None]) + x[1] * 2 * sigmoid(w[0])[:, None]
    if op == "bf16_matvec":
        return bf(ordered_logits(x[0], w[0]))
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
        conv = serial(buf * w[0])
        return bf(conv * sigmoid(conv)), buf[:, 1:]
    if op == "multi_delta_step":
        return delta_step(x, w)
    if op == "causal_mqa_step":
        return attention(x)
    if op == "sigmoid_topk_router":
        s = sigmoid(x[0])
        ids = (s + w[0]).argsort(descending=True, stable=True)[:, : x[1]]
        selected = s.gather(1, ids)
        return ids, selected / serial(torch.cat((selected.new_full((1,), 1e-20), selected.flatten()))) * 3.16
    if op == "latent_mxfp4":
        latent, ids, weights = x
        k = latent.numel()
        inner = w[0].shape[1] * 2 // k
        accum = torch.zeros_like(latent)
        for e, scale in zip(ids.flatten(), weights.flatten()):
            a, b, c, d = (t[e] for t in w)
            hidden = relu(bf(mx_projection(latent, a, b, inner, k)))
            accum += mx_projection(hidden, c, d, k, inner) * scale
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

        inputs = []
        for name in node["graph_slots"]["inputs"].values():
            if name in propagated:
                inputs.append(propagated[name])
            elif state is None or name in ("external:token", "external:position"):
                inputs.append(activation(name))
            else:
                raise ValueError(f"missing independent oracle activation {name}")
        weights = [get(n, seq.graph.weights[n][0]) for n in node.get("weight_refs", {}).values()]
        if op not in ("bf16_logits", "bf16_matvec", "bf16_token_lookup", "latent_mxfp4", "bf16_affine", "routed_mxfp4_swiglu", "routed_bf16_swiglu"):
            weights = [t.float() for t in weights]
        if op == "sigmoid_topk_router":
            inputs.append(node["params"]["K"])
        if state is not None and op == "bf16_logits":
            # Router scores use this same operation. Only the terminal
            # vocabulary projection is dead between capture boundaries.
            outputs = node["graph_slots"]["outputs"].values()
            if capture is None and seq.values["predictions"] in outputs:
                continue
            refs = ordered_logits(inputs[0], weights[0])
        else:
            if op in ("yarn_qkv", "sink_gqa_step", "selected_softmax", "plain_gqa_step", "split_rope_pack", "partial_interleaved_rope", "mla_yarn_step", "full_softmax_topk"):
                inputs.append(node["params"])
            refs = expected(op, inputs, weights)
        if not isinstance(refs, tuple):
            refs = (refs,)
        for name, ref in zip(node["graph_slots"]["outputs"].values(), refs, strict=True):
            result = activation(name)
            if op == "bf16_token_lookup":
                ref = ref.expand_as(result)
            ref = ref.reshape(result.shape)
            if route is not None and op in ("sigmoid_topk_router", "selected_softmax", "full_softmax_topk") and name == node["graph_slots"]["outputs"]["indices"]:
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


def private_arena(folder, layout):
    """Protect the weight file and reserve a fresh activation tail on Linux."""
    import ctypes
    import json
    import mmap
    import os
    import sys

    size, start = layout["total_size"], layout["activations_base"]
    descriptor = folder / "shared-weights.json"
    with (folder / "arena.bin").open("rb") as f:
        stored = os.fstat(f.fileno()).st_size
        if not descriptor.exists():
            if stored != size:
                raise ValueError("incorrect arena size")
            return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        if (not 0 < start < size or stored < start or
                json.loads(descriptor.read_text()) != {
                    "file_bytes": stored, "weights_end": start, "arena_bytes": size}):
            raise ValueError("shared weight size or layout mismatch")
        if not sys.platform.startswith("linux"):
            raise RuntimeError("shared weight mappings require Linux")
        # Reserve the full range before overlaying only the weight pages.
        # MAP_FIXED never reaches outside this owned anonymous allocation.
        area = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        address = ctypes.addressof(ctypes.c_char.from_buffer(area))
        mapping = ctypes.CDLL(None, use_errno=True).mmap
        mapping.restype = ctypes.c_void_p
        mapping.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_long]
        fixed = 0x10  # Linux MAP_FIXED
        if mapping(address, start, mmap.PROT_READ | mmap.PROT_WRITE,
                   mmap.MAP_PRIVATE | fixed, f.fileno(), 0) != address:
            area.close()
            raise OSError(ctypes.get_errno(), "shared weight mapping failed")
        return area


def replay_checked_sequence(folder, seq, ir, tokens, observe, *, boundaries=None, completed=None, route=None):
    """Compare trusted generated steps against independent PyTorch state."""
    if boundaries is None:
        boundaries = {len(tokens): observe}
    if not tokens or not boundaries or max(boundaries) != len(tokens) or min(boundaries) < 1:
        raise ValueError("invalid capture boundaries")
    state = {}

    def check(pos, memory, arena, regions, elapsed):
        compare(seq, memory, arena, propagate=True, state=state,
                capture=boundaries.get(pos + 1), route=route)
        if completed is not None and pos + 1 in boundaries:
            completed(pos + 1)

    _walk_native(folder, seq, ir, tokens, check)


def time_checked_sequence(folder, seq, ir, tokens, expected, rounds):
    """Reset state on every walk and bind each observed output to its X-Ray hash."""
    import hashlib

    if not tokens or len(tokens) != len(expected):
        raise ValueError("incomplete timing prefix")
    samples = []
    size = seq.d["vocab"] * 4

    def check(pos, memory, arena, regions, elapsed):
        region = regions[seq.values["predictions"]]
        offset = region["abs_offset"]
        if region["size"] < size or hashlib.sha256(arena[offset:offset + size]).hexdigest() != expected[pos]:
            raise ValueError(f"timed logits differ at prefix {pos + 1}")
        if pos == 0:
            samples.append([])
        samples[-1].append(elapsed / 1000)

    _walk_native(folder, seq, ir, tokens, check, repeats=rounds + 1)
    return samples[1:]


def _walk_native(folder, seq, ir, tokens, check, repeats=1):
    import ctypes
    import time
    import sys

    memory = ir["memory"]
    size = memory["arena"]["total_size"]
    regions = {b["name"]: b for b in memory["activations"]["buffers"]}
    entry = seq.graph.circuit["native_entry"]["function"]
    fn = getattr(ctypes.CDLL(str((folder / "generated.so").resolve())), entry)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    with private_arena(folder, memory["arena"]) as arena:
        if len(arena) != size:
            raise ValueError("incorrect arena size")
        address = ctypes.addressof(ctypes.c_uint8.from_buffer(arena))
        start = memory["arena"]["activations_base"]
        for _ in range(repeats):
            ctypes.memset(address + start, 0, size - start)
            with torch.inference_mode():
                for pos, token in enumerate(tokens):
                    if pos >= seq.d["context"] or type(token) is not int or not 0 <= token < seq.d["vocab"]:
                        raise ValueError("invalid capture token or position")
                    for key, value in (("token", token), ("position", pos)):
                        ctypes.c_int32.from_address(address + regions[key]["abs_offset"]).value = value
                    before = time.perf_counter_ns()
                    if fn(address, size):
                        raise ValueError(f"generated step failed at position {pos}")
                    elapsed = time.perf_counter_ns() - before
                    check(pos, memory, arena, regions, elapsed)
                    if len(tokens) >= 64 and (pos + 1) % 64 == 0:
                        print(f"Checked replay {pos + 1}/{len(tokens)}", file=sys.stderr, flush=True)
                    for old, new in seq.states.items():
                        a, b = regions[old], regions[new]
                        ctypes.memmove(address + a["abs_offset"], address + b["abs_offset"], a["size"])
