"""Independent causal prefill versus the generated token loop.

FP64 NumPy oracle follows DeepSeek-V4-Flash's inference/model.py without
checkpoint quantization. It never reads generated activations or cache rows.
"""

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.intellect4_decode import RATIOS, VOCAB, decode_graph, rotary_frequencies, step


def fixture(schema):
    rng = np.random.default_rng(773)
    weights = {}
    for name, (shape, dtype) in schema.items():
        if dtype == "I32":
            weights[name] = np.array([rng.permutation(256)[:6] for _ in range(VOCAB)], np.int32)
            continue
        w = rng.normal(size=shape) * 0.15
        # Scale the two residual branches per layer by depth. Otherwise small
        # accumulated FP32 errors can reorder a nearly tied sixth and seventh
        # expert, turning the continuous logit comparison into a routing test.
        if name.endswith("_ob.weight"):
            w /= np.sqrt(2 * len(RATIOS))
        if name.endswith(".bank"):
            w[:, 2] /= np.sqrt(2 * len(RATIOS))
        if name.endswith(".gamma"):
            w += 1
        if name.endswith("_oa.weight"):
            # Two independent groups as a block diagonal projection.
            w[:3, 8:] = 0
            w[3:, :8] = 0
        if name.endswith("_attn.params"):
            ratio = RATIOS[int(name.split("_")[0][1:])]
            w[:2] = rotary_frequencies(ratio, 2)
            w[4:12] += 1
            if ratio:
                w[12 : 26 if ratio == 4 else 20] += 1
        weights[name] = w.astype(np.float32)
    return weights


def rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def rope(x, positions, freq):
    z = x[..., -4::2] + 1j * x[..., -3::2]
    phase = np.exp(1j * positions[:, None] * freq)
    z = z * (phase[:, None] if x.ndim == 3 else phase)
    return np.concatenate(
        [x[..., :-4], np.stack([z.real, z.imag], axis=-1).reshape(x.shape[:-1] + (4,))], axis=-1
    )


def attention(x, qr, w, a, ratio, rows=None):
    n = len(x)
    t = np.arange(n)
    params = w[a + ".params"]
    freq, sink = params[:2], params[2:4]
    queries = qr @ w[a + "_q.weight"].T
    q = rope(rms(queries[:, :16].reshape(n, 2, 8)), t, freq)
    features = x @ w[a + "_features.weight"].T
    values = rope(rms(features[:, :8]) * params[4:12], t, freq)
    rows = t if rows is None else rows
    mask = (rows[:, None] >= t) & (rows[:, None] - t < 128)
    if ratio and n >= ratio:
        groups = n // ratio
        width = 14 if ratio == 4 else 8
        channels = 28 if ratio == 4 else 8
        f = features[: groups * ratio, 8 : 8 + 2 * channels].reshape(groups, ratio, 2, channels)
        v, gate = f[:, :, 0], f[:, :, 1] + params[12 + width :].reshape(ratio, channels)
        if ratio == 4:

            def overlap(z, fill):
                prev = np.pad(z[:-1, :, :14], ((1, 0), (0, 0), (0, 0)), constant_values=fill)
                return np.concatenate((prev, z[:, :, 14:]), axis=1)

            v, gate = overlap(v, 0), overlap(gate, -np.inf)
        prob = np.exp(gate - gate.max(axis=1, keepdims=True))
        pooled = (v * prob).sum(axis=1) / prob.sum(axis=1)
        starts = np.arange(groups) * ratio
        compressed = rope(rms(pooled[:, :8]) * params[12:20], starts, freq)
        eligible = rows[:, None] >= starts + ratio - 1
        if ratio == 4:
            keys = rope(rms(pooled[:, 8:]) * params[20:26], starts, freq)
            iq = rope(queries[:, 16:].reshape(n, 2, 6), t, freq)
            scores = np.maximum(0, iq[rows] @ keys.T) * features[rows, -2:, None]
            order = np.argsort(-np.where(eligible, scores.sum(axis=1), -np.inf), kind="stable")
            eligible &= np.argsort(order) < 512
        mask = np.concatenate((mask, eligible), axis=1)
        values = np.vstack((values, compressed))
    scores = np.where(mask[:, None], q[rows] @ values.T / np.sqrt(8), -np.inf)
    scores = np.concatenate((scores, np.broadcast_to(sink[None, :, None], (len(rows), 2, 1))), axis=-1)
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    return rope(prob[:, :, :-1] @ values, -rows, freq).reshape(len(rows), 16)


def prefill(tokens, weights):
    w = {k: v.astype(np.float64) if v.dtype == np.float32 else v for k, v in weights.items()}
    n = len(tokens)
    streams = np.repeat(w["embedding.table"][tokens, None, :], 4, axis=1)

    def pre(prefix):
        mix = rms(streams.reshape(n, 32)) @ w[prefix + "_mix.weight"].reshape(24, 32).T
        scale = w[prefix + "_coefficients.scale"]
        z = mix * np.repeat(scale, [4, 4, 16]) + w[prefix + "_coefficients.base"]
        pre_weights = 1 / (1 + np.exp(-z[:, :4])) + 1e-6
        post = 2 / (1 + np.exp(-z[:, 4:8]))
        mat = np.exp(z[:, 8:].reshape(n, 4, 4))
        mat = mat / mat.sum(axis=2, keepdims=True) + 1e-6
        for i in range(20):
            if i:
                mat /= mat.sum(axis=2, keepdims=True) + 1e-6
            mat /= mat.sum(axis=1, keepdims=True) + 1e-6
        x = np.einsum("ns,nsw->nw", pre_weights, streams)
        return rms(x) * w[prefix + "_norm.gamma"], post[:, :, None], mat.transpose(0, 2, 1) @ streams

    traces = {}
    for layer, ratio in enumerate([0, 0] + [4, 128] * 20 + [4]):
        a, f = f"l{layer}_attn", f"l{layer}_ffn"
        x, post, residual = pre(a)
        qr = rms(x @ w[a + "_qa.weight"].T) * w[a + "_qr.gamma"]
        output = attention(x, qr, w, a, ratio)
        traces[a] = output
        branch = output @ w[a + "_oa.weight"].T @ w[a + "_ob.weight"].T
        streams = residual + post * branch[:, None]
        x, post, residual = pre(f)
        scores = np.sqrt(np.logaddexp(0, x @ w[f + "_gate.weight"].T))
        if layer < 3:
            ids = w[f"blk.{layer}.ffn_gate_tid2eid.weight"][tokens]
        else:
            ids = np.argsort(-(scores + w[f"blk.{layer}.exp_probs_b.bias"]), kind="stable")[:, :6]
        traces[f + "_ids"] = ids
        routes = np.take_along_axis(scores, ids, axis=1)
        routes = 1.5 * routes / routes.sum(axis=1, keepdims=True)
        # Compute every expert, then gather. Native code visits only the selected six and shared.
        gate, up, down = w[f + ".bank"].transpose(1, 0, 2, 3)
        g = np.minimum(10, np.einsum("nw,eiw->nei", x, gate))
        u = np.clip(np.einsum("nw,eiw->nei", x, up), -10, 10)
        all_experts = np.einsum("nei,eiw->new", g / (1 + np.exp(-g)) * u, down)
        selected = all_experts[np.arange(n)[:, None], ids]
        branch = all_experts[:, -1] + np.sum(selected * routes[:, :, None], axis=1)
        traces[f] = branch
        streams = residual + post * branch[:, None]
    return pre("head")[0] @ w["logits.weight"].T, traces


def test_generated_decode(tmp_path):
    n = 258
    graph, config, schema = decode_graph(n)
    weights = fixture(schema)
    tokens = np.random.default_rng(42).integers(0, VOCAB, n)
    expected, traces = prefill(tokens, weights)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, schema, source_config=config
    )
    caches = [view(f"l{i}_attn_cache") for i in range(43)]
    actual = []
    for t, token in enumerate(tokens):
        if t == 125:
            checkpoint = [c.copy() for c in caches]
        if t == 127:
            # Corrupt only the last cursor. The other 42 candidates must not commit.
            caches[-1][0] -= 1
            frozen = [c.copy() for c in caches]
            with pytest.raises(ValueError, match="rejected"):
                step(run, arena, view, token, t)
            for before, after in zip(frozen, caches):
                np.testing.assert_array_equal(after, before)
            caches[-1][0] += 1
        actual.append(step(run, arena, view, token, t))
        np.testing.assert_array_equal(
            view("embedding")[0], np.tile(weights["embedding.table"][token], (4, 1))
        )
        for name, ref in traces.items():
            if name.endswith("_ids"):
                np.testing.assert_array_equal(np.sort(view(name, "int32")[0]), np.sort(ref[t]))
            elif t in (0, 2, 3, 6, 7, 15, 126, 127, 128, 129, 254, 255, 256, 257):
                np.testing.assert_allclose(
                    view(name)[0], ref[t], atol=2e-5, rtol=2e-5, err_msg=f"{name} at token {t}"
                )
    # Track aggregate drift and worst-case error independently over all 43 layers.
    assert np.sqrt(np.mean((np.asarray(actual) - expected) ** 2)) < 1e-6
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(np.argmax(actual, axis=1), expected.argmax(axis=1))
    for cache, snapshot in zip(caches, checkpoint):
        cache[:] = snapshot
    for t in range(125, n):
        np.testing.assert_array_equal(step(run, arena, view, tokens[t], t), actual[t])
    frozen = [c.copy() for c in caches]
    for pos in (0, n - 1, n, n + 1):
        with pytest.raises(ValueError, match="rejected"):
            step(run, arena, view, 1, pos)
    for before, after in zip(frozen, caches):
        np.testing.assert_array_equal(after, before)


def test_sparse_cutoff(tmp_path):
    """Full 64 x 512 geometry, 513 complete blocks, 512 selected."""
    from version.v8.scripts.intellect4_decode import geometry
    from version.v8.scripts.intellect4_preflight import stream_circuit

    position = 2052
    const, dims = geometry(4, position + 1, heads=64, dim=512, index_heads=64, index_dim=128, pairs=32)
    graph, config, _ = stream_circuit(1, 512)
    graph["name"] = "compressed_window_cutoff"
    graph["native_entry"]["function"] = "ck_compressed_window_cutoff"
    sizes = dict(
        position=1,
        queries=dims["Q"],
        features=dims["F"],
        cache=dims["C"],
        candidate=dims["C"],
        output=dims["O"],
    )
    graph["activation_buffers"] = {
        k: {"shape": [1, v] if k in ("queries", "features", "output") else [v]} for k, v in sizes.items()
    }
    graph["activation_bindings"] = {k: k for k in sizes}
    config["activation_buffer_dtypes"] = dict.fromkeys(sizes, "fp32")
    config["activation_buffer_dtypes"]["position"] = "i32"
    const.update({k + "_elements": v for k, v in sizes.items()}, params_elements=dims["P"])
    graph["block_types"]["block"]["body"]["ops"] = [
        dict(
            id="attend",
            op="compressed_window_step_checked",
            kernel="compressed_window_step_checked_f32",
            returns_status=True,
            params=dict(dims, call_constants=const),
            weight_refs=dict(params="params"),
            graph_slots=dict(
                inputs={k: "external:" + k for k in ("position", "queries", "features", "cache")},
                outputs=dict(output="output", candidate="candidate"),
            ),
        )
    ]
    params = np.ones(dims["P"], np.float32)
    params[:32] = rotary_frequencies(4)
    params[32:96] = np.linspace(-1, 1, 64)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, dict(params=params), {"params": ([len(params)], "F32")}, source_config=config
    )
    view("position", "int32")[0] = position
    cache = view("cache")
    cache[0] = position
    rng = np.random.default_rng(741)
    ring = cache[1:65537].reshape(128, 512)
    ring[:] = rng.normal(size=ring.shape)
    blocks = cache[65537 : 65537 + 513 * 640].reshape(513, 640)
    blocks[:, :512] = rng.normal(size=(513, 512))
    q = view("queries")[0, :32768].reshape(64, 512)
    q[:] = rng.normal(size=q.shape)
    iq = view("queries")[0, 32768:].reshape(64, 128)
    iq[:, 0] = 1
    view("features")[0, -64:] = 1
    # Make truncation, incorrect tie order or failure to prune visible.
    blocks[:, 512] = 1
    blocks[17, 512] = np.nextafter(np.float32(1), np.float32(0))
    blocks[17, :512] = 12
    blocks[-1, :512] = -12
    local = view("features")[0, :512]
    local[:] = rng.normal(size=512)

    def rotate64(x, sign=1):
        x = x.astype(np.float64).copy()
        z = x[..., -64::2] + 1j * x[..., -63::2]
        z *= np.exp(sign * 1j * position * params[:32].astype(np.float64))
        x[..., -64::2], x[..., -63::2] = z.real, z.imag
        return x

    recent = ring.copy()
    recent[position % 128] = rotate64(rms(local.astype(np.float64)))
    for dropped in (17, 512):
        if dropped == 512:
            blocks[17, 512] = 1
        before = cache.copy()
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(cache, before)
        candidate = view("candidate")
        assert candidate[0] == position + 1
        np.testing.assert_allclose(candidate[1:65537], recent.ravel(), atol=1e-6)
        memory = np.vstack((recent, np.delete(blocks[:, :512], dropped, axis=0))).astype(np.float64)
        scores = rotate64(rms(q.astype(np.float64))) @ memory.T / np.sqrt(512)
        scores = np.column_stack((scores, params[32:96]))
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        expected = rotate64((probs / probs.sum(axis=1, keepdims=True))[:, :-1] @ memory, -1)
        np.testing.assert_allclose(view("output").reshape(64, 512), expected, rtol=1e-5, atol=2e-6)
    cache[-1] = np.nan
    assert run(arena, len(arena)) != 0


@pytest.mark.parametrize("layer", [0, 2, 3])
def test_long_cache(tmp_path, layer):
    """Replay the exact lowered attention node across multiple ring wraps."""
    n = 2053
    graph, config, schema = decode_graph(n)
    weights = fixture(schema)
    name = f"l{layer}_attn"
    body = graph["block_types"]["block"]["body"]
    (node,) = [op for op in body["ops"] if op["id"] == name]
    body["ops"] = [node]
    slots = node["graph_slots"]
    for key, source in slots["inputs"].items():
        if not source.startswith("external:"):
            slots["inputs"][key] = "external:" + source
    used = {v.removeprefix("external:") for v in slots["inputs"].values()} | set(
        slots["outputs"].values()
    )
    for d in (
        graph["activation_buffers"],
        graph["activation_bindings"],
        config["activation_buffer_dtypes"],
    ):
        for k in list(d):
            if k not in used:
                del d[k]
    param = name + ".params"
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {param: weights[param]}, {param: schema[param]}, source_config=config
    )
    rng = np.random.default_rng(477)
    x = rng.normal(size=(n, 8))
    qr = rng.normal(size=(n, 6))
    rows = np.array(
        [
            0,
            2,
            3,
            4,
            7,
            8,
            126,
            127,
            128,
            254,
            255,
            256,
            510,
            511,
            512,
            2046,
            2047,
            2048,
            2050,
            2051,
            2052,
        ]
    )
    expected = attention(x, qr, weights, name, RATIOS[layer], rows)
    queries = qr @ weights[name + "_q.weight"].T
    features = x @ weights[name + "_features.weight"].T
    actual = []
    for pos in range(n):
        view("position", "int32")[0] = pos
        view(name + "_q")[:] = queries[pos]
        view(name + "_features")[:] = features[pos]
        assert run(arena, len(arena)) == 0
        view(name + "_cache")[:] = view(name + "_candidate")
        if pos in rows:
            actual.append(view(name)[0].copy())
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def test_sixth_expert_cutoff(tmp_path):
    """One ULP of score must beat the earlier slot. Equal scores keep the earlier slot."""
    from version.v8.scripts.intellect4_preflight import router_circuit

    graph, config, schema = router_circuit(30, rows=2, width=1, experts=256, top_k=6)
    gate, correction = schema
    projection = np.zeros((256, 1), np.float32)
    projection[45, 0] = 1
    bias = np.full(256, -1, np.float32)
    bias[:5] = 2
    bias[[29, 45]] = 0
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {gate: projection, correction: bias}, schema, source_config=config
    )
    # Near zero d(sqrt(softplus))/dx is ~0.30. 2^-22 moves the score one FP32 ULP.
    view("hidden")[:, 0] = [0, 2**-22]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(
        view("indices", "int32"), [list(range(5)) + [29], list(range(5)) + [45]]
    )
    np.testing.assert_allclose(view("route_weights").sum(axis=1), 1.5, atol=2e-7)
