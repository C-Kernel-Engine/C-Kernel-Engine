"""Bounded FP32 token replay for the INTELLECT-4 schedule, without checkpoint data.

The native entry sees one token and 43 independent cache inputs. The host
publishes the candidate caches only after all layers and the LM head succeed.
This is a small numerical fixture, not an importer for packed checkpoints.
"""

import json
from math import ceil, floor, log, pi, prod
from operator import index
from pathlib import Path

from version.v8.scripts.checked_circuit_authoring_v8 import linear as linear_node

from version.v8.scripts.intellect4_preflight import router_circuit, stream_circuit

# PrimeIntellect/INTELLECT-4 @ 77108025f8f549cb7a31a0d344ad4ce10ad46812
RATIOS = (0, 0) + (4, 128) * 20 + (4,)
WINDOW = 128
WIDTH, INNER, VOCAB, EXPERTS, K = 8, 12, 17, 256, 6
HEADS, DIM, INDEX_HEADS, INDEX_DIM, PAIRS = 2, 8, 2, 6, 2
RANK, TOP = 6, 512


def rotary_frequencies(ratio, pairs=32):
    """Pairwise RoPE, with the 65536-token YaRN ramp on compressed layers."""
    if ratio not in (0, 4, 128) or not 1 <= pairs <= 32:
        raise ValueError("invalid rotary geometry")
    base = 160000 if ratio else 10000
    low = max(0, floor(pairs * log(65536 / (32 * 2 * pi)) / log(base)))
    high = min(2 * pairs - 1, ceil(pairs * log(65536 / (2 * pi)) / log(base)))

    def freq(i):
        ramp = min(1, max(0, (i - low) / max(0.001, high - low))) if ratio else 0
        return base ** (-i / pairs) * (1 - ramp + ramp / 16)

    return [freq(i) for i in range(pairs)]


def geometry(
    ratio, capacity, *, heads=HEADS, dim=DIM, index_heads=INDEX_HEADS, index_dim=INDEX_DIM, pairs=PAIRS
):
    if ratio not in (0, 4, 128) or not 1 <= capacity <= 1048576:
        raise ValueError("invalid compression or context")
    ih, ix, top = (index_heads, index_dim, TOP) if ratio == 4 else (0, 0, 0)
    stride = dim + ix
    banks = 2 if ratio == 4 else 1
    channels = banks * stride if ratio else 0
    blocks = capacity // ratio if ratio else 0
    return dict(
        heads=heads,
        dim=dim,
        index_heads=ih,
        index_dim=ix,
        pairs=pairs,
        window=WINDOW,
        capacity=capacity,
        ratio=ratio,
        top_k=top,
    ), dict(
        Q=heads * dim + ih * ix,
        F=dim + 2 * channels + ih,
        O=heads * dim,
        C=1 + WINDOW * dim + blocks * stride + 2 * banks * ratio * channels,
        P=pairs + heads + dim + (stride if ratio else 0) + ratio * channels,
    )


def decode_graph(capacity=258):
    graph, config, _ = stream_circuit(1, WIDTH)
    graph["name"] = "intellect4_decode_probe"
    graph["native_entry"]["function"] = "ck_intellect4_decode_probe"
    buffers = graph["activation_buffers"] = {}
    types = config["activation_buffer_dtypes"] = {}
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    schema = {}

    def buffer(name, shape, dtype="fp32"):
        buffers[name] = {"shape": shape}
        types[name] = dtype
        return name

    def emit(name, kernel, inputs, weights, outputs, params, op=None):
        node = dict(
            id=name,
            kernel=kernel,
            op=op or kernel.removesuffix("_f32"),
            returns_status=True,
            params=params,
            graph_slots=dict(inputs=inputs, outputs=outputs),
        )
        if weights:
            node["weight_refs"] = weights
        ops.append(node)
        return name

    def checked(name, operation, inputs, dims, constants, extra=None):
        kernel = operation + "_checked_f32"
        path = Path(__file__).resolve().parents[1] / "kernel_maps" / (kernel + ".json")
        provider = json.loads(path.read_text())
        weights, outputs = {}, {}
        for kind in ("inputs", "weights", "outputs"):
            for p in provider[kind]:
                key = p["name"]
                shape = [dims[s] if isinstance(s, str) else s for s in p["shape"]]
                constants[key + "_elements"] = prod(shape)
                if kind == "weights":
                    weights[key] = name + "." + key
                    schema[weights[key]] = (shape, "F32")
                elif kind == "outputs":
                    outputs[key] = buffer(name if key == "output" else name + "_" + key, shape)
        return emit(
            name, kernel, inputs, weights, outputs, dict(dims, call_constants=constants, **(extra or {}))
        )

    def linear(name, source, n):
        k = buffers[source]["shape"][-1]
        node = linear_node(name, source, name, k, n, 1, name)
        del node["params"]["call_constants"]["linear_bias_elements"]
        schema[name + ".weight"] = ([n, k], "F32")
        return emit(
            name,
            "linear_rows_checked_no_bias_f32",
            {"input": source},
            {"weight": name + ".weight"},
            {"output": buffer(name, [1, n])},
            node["params"],
            "linear_rows_no_bias_scalar_fp64",
        )

    def norm(name, source):
        n = buffers[source]["shape"][-1]
        return checked(
            name,
            "rmsnorm_rows",
            {"input": source},
            dict(R=1, C=n),
            dict(input_stride=n, output_stride=n, rows=1, width=n),
            dict(eps=1e-6),
        )

    def transport(prefix, streams, branch=None):
        nodes = stream_circuit(1, WIDTH)[0]["block_types"]["block"]["body"]["ops"]
        coef = prefix + "_coefficients"
        if branch is None:
            mix = checked(
                prefix + "_mix",
                "stream_projection4",
                dict(streams=streams),
                dict(W=WIDTH),
                dict(width=WIDTH),
            )
            weights = dict(scale=coef + ".scale", base=coef + ".base")
            schema[weights["scale"]] = ([3], "F32")
            schema[weights["base"]] = ([24], "F32")
            emit(
                coef,
                nodes[0]["kernel"],
                dict(mix=mix),
                weights,
                dict(output=buffer(coef, [1, 24])),
                nodes[0]["params"],
            )
        inputs = dict(streams=streams, coefficients=coef)
        if branch is not None:
            inputs["branch"] = branch
        node = nodes[1 if branch is None else 2]
        name = prefix + ("_pre" if branch is None else "_post")
        shape = [1, WIDTH] if branch is None else [1, 4, WIDTH]
        return emit(name, node["kernel"], inputs, {}, dict(output=buffer(name, shape)), node["params"])

    buffer("position", [1], "i32")
    buffer("tokens", [1], "i32")
    streams = checked(
        "embedding",
        "embedding_streams4",
        dict(tokens="external:tokens"),
        dict(V=VOCAB, W=WIDTH),
        dict(vocab=VOCAB, width=WIDTH),
    )
    for i, ratio in enumerate(RATIOS):
        prefix = f"l{i}_"
        a, f = prefix + "attn", prefix + "ffn"
        x = norm(a + "_norm", transport(a, streams))
        qr = norm(a + "_qr", linear(a + "_qa", x, RANK))
        constants, dims = geometry(ratio, capacity)
        q = linear(a + "_q", qr, dims["Q"])
        kv = linear(a + "_features", x, dims["F"])
        cache = buffer(a + "_cache", [dims["C"]])
        context = checked(
            a,
            "compressed_window_step",
            dict(position="external:position", queries=q, features=kv, cache="external:" + cache),
            dims,
            constants,
        )
        low = linear(a + "_oa", context, RANK)
        streams = transport(a, streams, linear(a + "_ob", low, WIDTH))
        x = norm(f + "_norm", transport(f, streams))
        logits = linear(f + "_gate", x, EXPERTS)
        router, _, declarations = router_circuit(i, 1, WIDTH, EXPERTS, K, VOCAB)
        route = router["block_types"]["block"]["body"]["ops"][1]
        inputs = dict(route["graph_slots"]["inputs"], logits=logits)
        refs = route["weight_refs"]
        schema.update({v: declarations[v] for v in refs.values()})
        ids = buffer(f + "_ids", [1, K], "i32")
        routes = buffer(f + "_weights", [1, K])
        emit(
            f + "_router",
            route["kernel"],
            inputs,
            refs,
            dict(indices=ids, weights=routes),
            route["params"],
        )
        branch = checked(
            f,
            "routed_clamped_bank",
            dict(hidden=x, ids=ids, routes=routes),
            dict(W=WIDTH, I=INNER, S=EXPERTS + 1, K=K),
            dict(width=WIDTH, inner=INNER, slots=EXPERTS + 1, top_k=K),
        )
        streams = transport(f, streams, branch)
    # Only the first four pre coefficients are consumed by the terminal readout.
    linear("logits", norm("head_norm", transport("head", streams)), VOCAB)
    graph["activation_bindings"] = {k: k for k in buffers}
    return graph, config, schema


def step(run, arena, view, token, position):
    """Publish all caches together. Reject integers before narrowing to int32."""
    token, position = index(token), index(position)
    if not 0 <= token < VOCAB or not 0 <= position < 1048576:
        raise ValueError("invalid token or position")
    view("tokens", "int32")[0] = token
    view("position", "int32")[0] = position
    status = run(arena, len(arena))
    if status:
        raise ValueError(f"native decoder rejected step ({status})")
    for i in range(len(RATIOS)):
        view(f"l{i}_attn_cache")[:] = view(f"l{i}_attn_candidate")
    return view("logits")[0].copy()
