"""Independent float64 equations and generated artifact checks for mixed CPU prefixes."""

import json
import re
import tempfile
import unittest
from pathlib import Path
import numpy as np
from version.v8.scripts.mixed_prefix_v8 import declare, initialize, compile_prefix


def oracle(cfg, weights, x):
    t, h, c = cfg["tokens"], cfg["heads"], cfg["width"]
    d = c // h
    x = x.astype("f8")
    w = {k: v.astype("f8") for k, v in weights.items()}
    result = {}

    def norm(y, k):
        return y / np.sqrt(np.mean(y * y, axis=-1, keepdims=True) + 1e-6) * w[k + ".weight"]

    def fc(y, k):
        return y @ w[k + ".weight"].T + w.get(k + ".bias", 0)

    def rotate(z):
        angles = np.arange(t)[:, None, None] * 1000000.0 ** (-2 * np.arange(d // 2) / d)
        a, b = np.split(z, 2, axis=-1)
        return np.concatenate(
            (a * np.cos(angles) - b * np.sin(angles), a * np.sin(angles) + b * np.cos(angles)),
            axis=-1,
        )

    for i, layer in enumerate(cfg["order"]):
        kind = cfg["blocks"][layer]
        p = f"step{i}_"
        key = f"model.layers.{layer}."
        a = norm(x, key + "input_layernorm")
        q, k, v = [fc(a, key + "self_attn." + name + "_proj").reshape(t, -1, d) for name in "qkv"]
        if kind == "delta":
            g = fc(a, key + "g")
            beta = fc(a, key + "beta")
            state = np.zeros((h, d, d))
            out = []
            for row in range(t):
                query, keys = [
                    r / np.sqrt((r * r).sum(axis=-1, keepdims=True) + 1e-6)
                    for r in (q[row], k[row])
                ]
                state /= 1 + np.exp(g[row, :, None, None])
                error = v[row] - np.einsum("hi,hij->hj", keys, state)
                state += (
                    keys[:, :, None] * error[:, None, :] / (1 + np.exp(-beta[row, :, None, None]))
                )
                out.append(np.einsum("hi,hij->hj", query, state) / np.sqrt(d))
            result[p + "state"] = state
            mix = np.stack(out)
        else:
            copies = 2 if kind == "gqa" else 1
            q = rotate(q)
            k = np.repeat(rotate(k), copies, axis=1)
            v = np.repeat(v, copies, axis=1)
            scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(d)
            distance = np.arange(t)[:, None] - np.arange(t)
            size = cfg["window"] if kind == "window" else t
            scores[:, (distance < 0) | (distance >= size)] = -np.inf
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            mix = np.einsum("hts,shd->thd", prob, v)
        result[p + "attention_token"] = mix.reshape(t, c)
        x = x + fc(mix.reshape(t, c), key + "self_attn.o_proj")
        result[p + "residual"] = x
        z = norm(x, key + "post_attention_layernorm")
        gate = fc(z, key + "mlp.gate_proj")
        x = x + fc(gate / (1 + np.exp(-gate)) * fc(z, key + "mlp.up_proj"), key + "mlp.down_proj")
        result[p + "output"] = x
    result["final_norm"] = norm(x, "model.norm")
    result["logits"] = fc(result["final_norm"], "readout")
    return result


def verify_plan(folder, graph):
    calls = json.loads((folder / "call.json").read_text())["operations"]
    ops = graph["block_types"]["block"]["body"]["ops"]
    source = (folder / "generated.c").read_text()
    defines = {k: int(v) for k, v in re.findall(r"^#define (\w+) (\d+)u$", source, re.M)}
    layout = json.loads((folder / "layout.json").read_text())["memory"]
    slots = {}
    for category, items in [
        ("buffer_ref", layout["activations"]["buffers"]),
        ("weight_ref", layout["weights"]["entries"]),
    ]:
        for item in items:
            if "define" in item:
                assert defines[item["define"]] == item["abs_offset"]
                slots[category, item["name"]] = item["define"]
    emitted = re.findall(r"^    status = (\w+)\((.*)\);$", source, re.M)
    for op, call, (symbol, params) in zip(ops, calls, emitted, strict=True):
        assert call["template_op_id"] == op["id"] and op["kernel"] == call["call_abi"]["kernel_id"]
        assert symbol == call["function"]
        assert params == ", ".join(a["expr"] for a in call["args"]), op["id"]
        for a in call["args"]:
            for category in ("buffer_ref", "weight_ref"):
                if category in a:
                    assert a["expr"].endswith("+ " + slots[category, a[category]] + ")"), a
            if a["source"] == "null":
                assert a["expr"] == "NULL" and a["name"] not in op.get("weight_refs", {})
                continue
            role, name = a["source"].split(":", 1)
            if role == "weight":
                assert op["weight_refs"][name] == a["weight_ref"]
            elif role in ("activation", "output"):
                buf = op["graph_slots"]["inputs" if role == "activation" else "outputs"][name]
                assert buf.removeprefix("external:") == a["buffer_ref"]
            elif role == "runtime":
                assert int(a["expr"]) == op["params"]["call_constants"][name]
            elif role == "const":
                assert a["expr"] == name
            elif role == "param":
                np.testing.assert_allclose(float(a["expr"].rstrip("f")), op["params"][name])
            else:
                raise ValueError(role)
    return len(calls)


def audit(folder, graph, weights, seed=19):
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable audit assertions")
    fn, arena, view, library = compile_prefix(folder, graph, weights)
    calls = verify_plan(folder, graph)
    cfg = graph["contract"]["runtime_invariants"]
    x = np.random.default_rng(seed).normal(size=view("embeddings").shape).astype("f4")
    assert fn(arena, len(arena) - 1) == -2
    assert fn(None, len(arena)) == -2
    entries = json.loads((folder / "layout.json").read_text())["memory"]["weights"]["entries"]
    assert len(entries) == len(weights)

    def verify_weights():
        for entry in entries:
            w = weights[entry["name"]]
            assert entry["size"] == w.nbytes
            assert (
                memoryview(arena)
                .cast("B")[entry["abs_offset"] : entry["abs_offset"] + w.nbytes]
                .tobytes()
                == w.tobytes()
            )

    verify_weights()
    first = None
    worst = 0.0
    for i, inputs in enumerate([x, -x, np.zeros_like(x), x]):
        view("embeddings")[:] = inputs
        assert fn(arena, len(arena)) == 0
        expected = oracle(cfg, weights, inputs)
        for name, y in expected.items():
            actual = view(name)
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, y, rtol=1e-5, atol=3e-6, err_msg=name)
            worst = max(worst, float(np.max(abs(actual - y))))
        if i == 0:
            first = view("logits").copy()
        elif i == 3:
            np.testing.assert_array_equal(first, view("logits"))
    changed = x.copy()
    changed[-1] *= -1
    view("embeddings")[:] = changed
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(first[:-1], view("logits")[:-1])
    assert not np.array_equal(first[-1], view("logits")[-1])
    verify_weights()
    return dict(
        calls=calls,
        tensors=len(expected),
        max_error=worst,
        arena_bytes=len(arena),
        parameters=sum(a.size for a in weights.values()),
        last_token=int(first[-1].argmax()),
    )


class MixedPrefix(unittest.TestCase):
    def test_mixed(self):
        for blocks, order in [
            (["gqa", "delta", "window", "full"], [0, 1, 2, 3, 3]),
            (["window", "full", "delta", "gqa"], [0, 1, 2, 3, 1, 2, 3]),
        ]:
            with self.subTest(order=order), tempfile.TemporaryDirectory() as folder:
                g = declare(blocks, order)
                audit(Path(folder), g, initialize(g))

    def test_reject_wrong_graph_or_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            g = declare(["delta", "gqa"], [0, 1])
            w = initialize(g)
            g["contract"]["runtime_invariants"]["order"] = [1, 0]
            with self.assertRaisesRegex(ValueError, "execution order"):
                compile_prefix(folder, g, w)
            g["contract"]["runtime_invariants"]["order"] = [0, 1]
            w["model.layers.0.beta.weight"][0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "Invalid weight"):
                compile_prefix(folder, g, w)
            del w["model.layers.0.beta.weight"]
            with self.assertRaisesRegex(ValueError, "Missing"):
                compile_prefix(folder, g, w)

    def test_reject(self):
        for blocks, order in [(["bad"], [0]), (["full"], [1]), (["full", "delta"], [0])]:
            with self.assertRaises(ValueError):
                declare(blocks, order)
