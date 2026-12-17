"""Independent, full-prefix GLM oracle over publisher tensors before packing."""
import argparse
import ctypes
import json
import subprocess
from pathlib import Path

import numpy as np

from scripts.audit_mtp_sources import SOURCES, inspect_local
from tests.test_v8_mimo_mtp import check_entry
from version.v8.scripts.build_mtp_pair_v8 import checkpoint_reader, compile_entry
from version.v8.scripts.glm_mtp_v8 import glm_decoder, glm_reader


def quantized_reference(c, read):
    """Simulate representable levels directly, before circuit permutations and packing."""
    def scale(maximum, levels):
        return np.maximum((maximum / levels).astype("f2").astype("f4"), 2.**-24)

    def quantized(key, shape):
        biased = c["attention_bias"] and key.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight"))
        if len(shape) != 2 or biased or key.endswith(".mlp.gate.weight"):
            yield from read(key, shape)
            return
        factor = np.float32(1)
        if key.endswith("q_b_proj.weight") and c.get("rope_scaling"):
            factor = np.float32((1+.1*np.log(c["rope_scaling"]["factor"]))**2)
        for part in read(key, shape):
            if ".mlp.experts." in key and key.endswith(("gate_proj.weight", "up_proj.weight")):
                x = part.reshape(-1, 8, 32)
                minimum = np.maximum(-x.min(-1, keepdims=True), 0)
                step = (np.maximum(x.max(-1, keepdims=True), 0) + minimum)/15
                def group(values):
                    d = scale(values.max(1, keepdims=True), 63)
                    return np.clip(np.round(values / d), 0, 63)*d
                m, s = group(minimum), group(step)
                levels = np.clip(np.round((x+m)/np.where(s > 0, s, 1)), 0, 15)
                yield (levels*s-m).reshape(part.shape)
            else:
                # Value heads occupy QK-width slots at the output projection.
                # Padded columns participate in the 32-wide scale grouping.
                columns = None
                if key.endswith(".self_attn.o_proj.weight") and c["model_type"] == "deepseek_v3":
                    width = c["qk_nope_head_dim"] + c["qk_rope_head_dim"]
                    head, lane = np.divmod(np.arange(part.shape[1]), c["v_head_dim"])
                    columns = head*width + lane
                    expanded = np.zeros((len(part), c["num_attention_heads"]*width), dtype="f4")
                    expanded[:, columns] = part
                    part = expanded
                x = (part*factor).reshape(-1, 32)
                d = scale(np.max(np.abs(x), axis=1, keepdims=True), 127)
                decoded = (np.clip(np.round(x/d), -127, 127)*d/factor).reshape(part.shape)
                yield decoded if columns is None else decoded[:, columns]
    return quantized


def mix_experts(ids, weights, outputs):
    """Keep slots in rank order, but sum FP32 terms in ascending expert ID order."""
    result = np.zeros_like(outputs[0])
    for slot in np.argsort(ids, kind="stable"):
        result += weights[slot] * outputs[slot]
    return result


def reference(c, read, tokens, previous=None, *, trace=None, activation_source=None, expert_source=None):
    rows = len(tokens)
    w, h = c["hidden_size"], c["num_attention_heads"]
    v, e, k = c["vocab_size"], c["n_routed_experts"], c["num_experts_per_tok"]
    inner = c["moe_intermediate_size"]
    draft = previous is not None
    stem = f"model.layers.{c['num_hidden_layers']}." if draft else "model."

    deepseek = c["model_type"] == "deepseek_v3"

    def weight(name, shape):
        return np.concatenate(list(read(stem+name, shape)))

    def project(x, name, out, bias=False):
        if expert_source is not None and name.startswith("mlp.experts."):
            from tests.mtp_q8_oracle import expert_projection, projection
            parts = expert_source(stem+name+".weight", [out, x.shape[-1]])
            if name.endswith("down_proj"):
                return np.concatenate([projection(x[None], part)[0] for part in parts])
            return np.concatenate([expert_projection(x, part) for part in parts])
        if (activation_source is not None and not bias and name != "mlp.gate"
                and not name.startswith("mlp.experts.")):
            # Start from original weights. Repacking rounded Q8 levels can change the scale.
            from tests.mtp_q8_oracle import projection
            parts = activation_source(stem+name+".weight", [out, x.shape[-1]])
            return np.concatenate([projection(x, part) for part in parts], axis=-1)
        # Checked projection contracts accumulate FP32 operands in FP64.
        # Stream the vocabulary head rather than expanding it all in FP64.
        y = np.concatenate([np.matmul(x, part.T, dtype=np.float64)
                            for part in read(stem+name+".weight", [out, x.shape[-1]])], axis=-1)
        if bias:
            y += weight(name+".bias", [out])
        return y.astype("f4")

    def norm(x, name):
        mean = (x*x).mean(-1, keepdims=True, dtype=np.float64).astype("f4")
        inv = 1 / np.sqrt(mean + c["rms_norm_eps"])
        return x * inv * weight(name+".weight", [x.shape[-1]])

    def rotate(x, interleaved):
        r = x.shape[-1]
        t = np.arange(rows)[:, None, None] * c["rope_theta"]**(-np.arange(0, r, 2)/r)
        if deepseek:
            y = c["rope_scaling"]
            wavelengths = y["original_max_position_embeddings"]/(2*np.pi)
            index = lambda beta: np.log(wavelengths/beta)*r/(2*np.log(c["rope_theta"]))
            lo, hi = np.floor(index(y["beta_fast"])), np.ceil(index(y["beta_slow"]))
            ramp = np.clip((np.arange(r//2)-lo)/(hi-lo), 0, 1)
            t = (1-ramp)*t + ramp*t/y["factor"]
        a, b = (x[..., ::2], x[..., 1::2]) if interleaved else np.split(x, 2, axis=-1)
        cos, sin = np.cos(t).astype("f4"), np.sin(t).astype("f4")
        return np.concatenate((a*cos-b*sin, a*sin+b*cos), axis=-1)

    # The declared SiLU and router contracts use scalar expf. Vectorized
    # NumPy exp can differ by an ULP and compound across routed blocks.
    expf = ctypes.CDLL(None).expf
    expf.argtypes, expf.restype = [ctypes.c_float], ctypes.c_float

    def sigmoid_denominator(values):
        exponent = np.fromiter(map(expf, (-values).flat), dtype="f4", count=values.size)
        return 1 + exponent.reshape(values.shape)

    def expert(t, key, width):
        g = project(t, key+"gate_proj", width)
        u = project(t, key+"up_proj", width)
        return project(g/sigmoid_denominator(g)*u, key+"down_proj", w)

    def block(x, routed, layer):
        z = norm(x, "input_layernorm")
        if c["model_type"] == "glm4_moe_lite" or deepseek:
            a, r, d = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
            qr, kr = c["q_lora_rank"], c["kv_lora_rank"]
            qa = norm(project(z, "self_attn.q_a_proj", qr), "self_attn.q_a_layernorm")
            q = project(qa, "self_attn.q_b_proj", h*(a+r)).reshape(rows, h, a+r)
            q = np.concatenate([q[..., :a], rotate(q[..., a:], True)], axis=-1)
            ka = project(z, "self_attn.kv_a_proj_with_mqa", kr+r)
            latent = norm(ka[:, :kr], "self_attn.kv_a_layernorm")
            kv = project(latent, "self_attn.kv_b_proj", h*(a+d)).reshape(rows, h, a+d)
            key = np.concatenate([kv[..., :a], rotate(ka[:, None, kr:], True).repeat(h, axis=1)], axis=-1)
            value = kv[..., a:]
        else:
            d, kv_heads = c["head_dim"], c["num_key_value_heads"]
            r = d//2
            q, key, value = [project(z, "self_attn."+name+"_proj", heads*d, True).reshape(rows, heads, d)
                             for name, heads in (("q", h), ("k", kv_heads), ("v", kv_heads))]
            q, key = [np.concatenate([rotate(t[..., :r], False), t[..., r:]], axis=-1) for t in (q, key)]
            key, value = [t.repeat(h//kv_heads, axis=1) for t in (key, value)]
        scale = q.shape[-1]**-0.5
        if deepseek:
            scale *= (1 + .1*np.log(c["rope_scaling"]["factor"]))**2
        # Decode rounds scores once before computing probabilities in FP64.
        scores = (np.einsum("thd,shd->hts", q, key, dtype="f8") * scale).astype("f4").astype("f8")
        scores[:, np.triu(np.ones((rows, rows), dtype=bool), 1)] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        attn = np.einsum("hts,shd->thd", prob/prob.sum(-1, keepdims=True), value)
        x = x + project(attn.astype("f4").reshape(rows, -1), "self_attn.o_proj", w)
        if trace is not None:
            trace[f"b{layer}_residual"] = x
        z = norm(x, "post_attention_layernorm")
        if not routed:
            return x + expert(z, "mlp.", c["intermediate_size"])
        gate = 1/sigmoid_denominator(project(z, "mlp.gate", e))
        choices = gate + weight("mlp.gate.e_score_correction_bias", [e])
        if deepseek:
            groups = choices.reshape(rows, c["n_group"], -1)
            scores = np.sort(groups, axis=2)[:, :, -2:].sum(-1)
            rejected = np.argsort(-scores, kind="stable")[:, c["topk_group"]:]
            groups[np.arange(rows)[:, None], rejected] = -np.inf
        ids = np.argsort(-choices, kind="stable")[:, :k]
        mix = np.take_along_axis(gate, ids, axis=1)
        mix = mix/(np.cumsum(mix, axis=1)[:, -1:] + 1e-20)*c["routed_scaling_factor"]
        if trace is not None:
            trace[f"b{layer}_indices"] = ids.astype("i4")
            trace[f"b{layer}_route_weights"] = mix

        y = np.zeros_like(z)
        for i in range(rows):
            outputs = [expert(z[i], f"mlp.experts.{idx}.", inner) for idx in ids[i]]
            y[i] = mix_experts(ids[i], mix[i], outputs)
        if trace is not None:
            trace[f"b{layer}_mixture"] = y
        return x + (y + expert(z, "mlp.shared_experts.", inner))

    x = weight("embed_tokens.weight", [v, w])[tokens]
    if draft:
        x = project(np.concatenate([norm(x, "enorm"), norm(previous, "hnorm")], axis=1), "eh_proj", w)
        final = norm(block(x, True, 0), "shared_head.norm")
        return final, project(final, "shared_head.head", v)
    for i in range(c["num_hidden_layers"]):
        stem = f"model.layers.{i}."
        x = block(x, i >= c["first_k_dense_replace"], i)
        if trace is not None:
            trace[f"b{i}_state"] = x
    stem = ""
    final = norm(x, "model.norm")
    return final, project(final, "lm_head", v)


def verify_pair(c, read, folder, prompt, count, depth, *, activation_source=None, expert_source=None):
    """Verify every emitted ID, target row and conditioned draft row."""
    if activation_source is not None and c["model_type"] not in ("glm4_moe_lite", "glm4_moe"):
        raise ValueError("Q8 activation replay requires GLM projection geometry")
    if len(prompt) < 2 or min(count, depth) <= 0 or min(prompt) < 0 or max(prompt) >= c["vocab_size"]:
        raise ValueError("invalid pair replay bounds")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], check=True, cwd=folder)

    def run(d, batch):
        args = ["./decode"] + (["--batch"] if batch else [])
        return json.loads(subprocess.check_output([*args, str(d), str(count), *map(str, prompt)], cwd=folder))

    baseline, serial, batch = run(0, False), run(depth, False), run(depth, True)
    ids = baseline["tokens"]
    if (len(ids) != count or serial["tokens"] != ids or batch != serial or not serial["proposed"]
            or sum(serial[k] for k in ("accepted", "bonuses", "corrections")) != count):
        raise ValueError(f"native pair disagreement: {baseline} {serial} {batch}")
    tokens = prompt + ids[:-1]
    trace = {}
    target = reference(c, read, tokens, trace=trace, activation_source=activation_source, expert_source=expert_source)
    oracle_ids = target[1][len(prompt)-1:].argmax(-1).tolist()
    print(json.dumps(dict(native=serial, oracle=oracle_ids)), flush=True)
    check_entry(folder, "target", tokens, target, trace=trace)
    if oracle_ids != ids:
        raise ValueError("target greedy ID mismatch")
    previous = target[0][:-1]
    trace = {}
    draft = reference(c, read, tokens[1:], previous, trace=trace, activation_source=activation_source, expert_source=expert_source)
    check_entry(folder, "draft", tokens[1:], draft, previous, trace=trace)
    print(json.dumps(dict(target_rows=len(tokens), draft_ids=draft[1].argmax(1).tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--q8-experts", action="store_true")
    parser.add_argument("--q8-activations", action="store_true")
    parser.add_argument("--verify-pair", action="store_true", help="validate an existing full pair")
    parser.add_argument("--prompt", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--depth", type=int, default=2)
    args = parser.parse_args()
    if (args.q8_activations or args.q8_experts) and not (args.packed and args.verify_pair):
        parser.error("quantized activations require --packed --verify-pair")
    c = json.loads((args.checkpoint/"config.json").read_text())
    row, = [s for s in json.loads(SOURCES.read_text()) if s["model_type"] == c["model_type"]]
    status = inspect_local(row, args.checkpoint)
    if status["status"] != "detected":
        raise ValueError(status)
    print(status, flush=True)
    read = checkpoint_reader(args.checkpoint)
    if args.verify_pair:
        verify_pair(c, quantized_reference(c, read) if args.packed else read,
                    args.output, args.prompt, args.count, args.depth,
                    activation_source=read if args.q8_activations else None,
                    expert_source=read if args.q8_experts else None)
        raise SystemExit(0)
    args.output.mkdir(parents=True)
    build = glm_decoder
    if c["model_type"] == "deepseek_v3":
        from version.v8.scripts.deepseek_mtp_v8 import deepseek_decoder
        build = deepseek_decoder
    graph, config = build(c, 8, draft=True)
    if args.packed:
        from version.v8.scripts.mtp_packing_v8 import packed_graph
        graph = packed_graph(graph)
    compile_entry(args.output/"draft", "draft", graph, config, glm_reader(c, read))
    if args.packed:
        read = quantized_reference(c, read)
    tokens = [1, 2, 3]
    prev = np.random.default_rng(1649).standard_normal((3, c["hidden_size"]), dtype=np.float32)
    expected = reference(c, read, tokens, prev)
    check_entry(args.output, "draft", tokens, expected, prev)
    print(row["repo"], "cached draft proposals", expected[1].argmax(1).tolist())
