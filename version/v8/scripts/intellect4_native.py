"""Author the IQ2_XS token circuit. The compiler owns all provider calls."""

from math import prod
from version.v8.scripts.intellect4_decode import RATIOS
from version.v8.scripts.intellect4_precision import attention_graph, bank_graph
from version.v8.scripts.intellect4_preflight import stream_circuit, gguf
from version.v8.scripts.checked_circuit_authoring_v8 import linear as linear_node

D, V = 4096, 129280


def decoder(capacity):
    graph, config, _ = stream_circuit(1, D)
    graph["name"] = "intellect4_iq2_xs"
    graph["native_entry"]["function"] = "ck_intellect4_decode"
    config.update(vocab_size=V, context_length=capacity, max_seq_len=capacity)
    buffers = graph["activation_buffers"] = {}
    types = config["activation_buffer_dtypes"] = {}
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    schema = {}

    def buf(name, size, dtype="fp32"):
        if name in buffers:
            raise ValueError(name)
        buffers[name] = {"shape": size if isinstance(size, list) else [1, size]}
        types[name] = dtype
        return name

    def length(key):
        return prod(buffers[key]["shape"])

    def weight(name, shape, dtype="F32"):
        if name in schema:
            raise ValueError(name)
        schema[name] = (shape, dtype)
        return name

    def emit(name, op, inputs, size, params, weights=None, kernel=None):
        node = dict(
            id=name,
            op=op,
            kernel=kernel or op + "_f32",
            returns_status=True,
            params=params,
            graph_slots=dict(inputs=inputs, outputs=dict(output=buf(name, size))),
        )
        if weights:
            node["weight_refs"] = weights
        ops.append(node)
        return name

    def concat(name, a, b, rows=1):
        l, r = length(a), length(b)
        assert l % rows == r % rows == 0
        return emit(
            name,
            "concat_feature_rows_checked",
            dict(left=a, right=b),
            l + r,
            dict(
                R=rows,
                L=l // rows,
                C=r // rows,
                J=(l + r) // rows,
                call_constants=dict(
                    left_elements=l,
                    right_elements=r,
                    output_elements=l + r,
                    rows=rows,
                    left_width=l // rows,
                    right_width=r // rows,
                    width=(l + r) // rows,
                ),
            ),
        )

    def project(name, x, n, key, fmt="q8_0"):
        k = length(x)
        ref = weight(key, [n, k], fmt.upper())
        if fmt == "f32":
            node = linear_node(name, x, name, k, n, 1, name)
            del node["params"]["call_constants"]["linear_bias_elements"]
            return emit(
                name,
                "linear_rows_no_bias_scalar_fp64",
                dict(input=x),
                n,
                node["params"],
                dict(weight=ref),
                "linear_rows_checked_no_bias_f32",
            )
        op = "linear_rows_" + fmt + "_checked"
        size = n * gguf.ggml_row_bytes(getattr(gguf, "GGML_TYPE_" + fmt.upper()), k)
        return emit(
            name,
            op,
            dict(input=x),
            n,
            dict(
                M=1,
                N=n,
                K=k,
                call_constants=dict(
                    input_elements=k, output_elements=n, weight_bytes=size, rows=1, width=k, channels=n
                ),
            ),
            dict(weight=ref),
        )

    def norm(name, x, key):
        k = length(x)
        return emit(
            name,
            "rmsnorm_rows_checked",
            dict(input=x),
            k,
            dict(
                R=1,
                C=k,
                eps=1e-6,
                call_constants=dict(
                    input_elements=k,
                    output_elements=k,
                    gamma_elements=k,
                    input_stride=k,
                    output_stride=k,
                    rows=1,
                    width=k,
                ),
            ),
            dict(gamma=weight(key, [k])),
        )

    def pre(stream, branch):
        label = p + branch
        hc = b + "hc_" + branch
        m = project(label + "_proj", stream, 24, hc + "_fn.weight")
        mix = emit(
            label + "_mix",
            "stream_rescale4_checked",
            dict(streams=stream, mix=m),
            24,
            dict(
                W=D,
                call_constants=dict(
                    streams_elements=4 * D, mix_elements=24, output_elements=24, width=D
                ),
            ),
        )
        coef = emit(
            label + "_coef",
            "manifold_coefficients4_checked",
            dict(mix=mix),
            24,
            transport[0]["params"],
            dict(scale=weight(hc + "_scale.weight", [3]), base=weight(hc + "_base.weight", [24])),
        )
        inputs = dict(streams=stream, coefficients=coef)
        x = emit(label + "_pre", "manifold_pre4_checked", inputs, D, transport[1]["params"])
        return norm(label + "_norm", x, b + branch + "_norm.weight"), inputs

    def post(key, inputs, y):
        return emit(
            key, "manifold_post4_checked", dict(inputs, branch=y), [1, 4 * D], transport[2]["params"]
        )

    transport = stream_circuit(1, D)[0]["block_types"]["block"]["body"]["ops"]
    buf("tokens", [1], "i32")
    buf("position", [1], "i32")
    buf("lookup", [256], "i32")
    x = emit(
        "embedding",
        "embedding_lookup_q8_0_checked",
        dict(ids="external:tokens"),
        D,
        dict(
            T=1,
            V=V,
            C=D,
            call_constants=dict(
                ids_elements=1,
                table_bytes=V * D // 32 * 34,
                output_elements=D,
                tokens=1,
                vocabulary=V,
                width=D,
            ),
        ),
        dict(table=weight("token_embd.weight", [V, D], "Q8_0")),
    )
    pair = concat("pair", x, x)
    streams = concat("initial", pair, pair)
    for i, ratio in enumerate(RATIOS):
        p = f"l{i}_"
        b = f"blk.{i}."
        wide = "q6_k" if i == 0 else "q5_k"
        x, inputs = pre(streams, "attn")
        qr = norm(
            p + "qr", project(p + "qa", x, 1024, b + "attn_q_a.weight"), b + "attn_q_a_norm.weight"
        )
        q = project(p + "qb", qr, 32768, b + "attn_q_b.weight", wide)
        f = project(p + "kv", x, 512, b + "attn_kv.weight")
        if ratio:
            for role in ("kv", "gate"):
                v = project(
                    p + "compress_" + role,
                    x,
                    1024 if ratio == 4 else 512,
                    b + "attn_compressor_" + role + ".weight",
                )
                if ratio == 4:
                    idx = project(
                        p + "index_" + role, x, 256, b + "indexer_compressor_" + role + ".weight"
                    )
                    v = concat(p + "banks_" + role, v, idx, 2)
                f = concat(p + "f_" + role, f, v)
        if ratio == 4:
            q = concat(p + "query", q, project(p + "iq", qr, 8192, b + "indexer.attn_q_b.weight"))
            f = concat(p + "features", f, project(p + "iw", x, 64, b + "indexer.proj.weight", "f32"))
        attn, _, params = attention_graph(ratio, capacity)
        node = attn["block_types"]["block"]["body"]["ops"][0]
        c = node["params"]["call_constants"]
        assert c["queries_elements"] == length(q) and c["features_elements"] == length(f)
        cache = buf(p + "cache", [c["cache_elements"]])
        y = emit(
            p + "context",
            node["op"],
            dict(position="external:position", queries=q, features=f, cache="external:" + cache),
            32768,
            node["params"],
            dict(params=weight(p + "params", params["params"][0])),
        )
        ops[-1]["graph_slots"]["outputs"]["candidate"] = buf(p + "candidate", [c["cache_elements"]])
        for group in range(8):
            v = emit(
                p + f"part{group}",
                "column_slice_f32_checked",
                dict(input=y),
                D,
                dict(
                    R=1,
                    C=32768,
                    N=D,
                    START=D * group,
                    call_constants=dict(
                        input_elements=32768, output_elements=D, r=1, c=32768, n=D, start=D * group
                    ),
                ),
                kernel="column_slice_f32_checked",
            )
            part = project(p + f"oa{group}", v, 1024, b + f"attn_output_a.weight.{group}", wide)
            low = part if group == 0 else concat(p + f"low{group}", low, part)
        mid = post(p + "attn_post", inputs, project(p + "ob", low, D, b + "attn_output_b.weight", wide))
        x, inputs = pre(mid, "ffn")
        bank, _, declarations = bank_graph("IQ2_XS", i, slots=256)
        _, route, expert = bank["block_types"]["block"]["body"]["ops"]
        scores = project(p + "scores", x, 256, b + "ffn_gate_inp.weight", "f32")
        for k, (shape, dtype) in list(declarations.items())[1:]:
            weight(k, shape, dtype)
        route["id"] = p + "router"
        route["graph_slots"]["inputs"]["logits"] = scores
        ids = buf(p + "ids", [1, 6], "i32")
        routes = buf(p + "routes", 6)
        route["graph_slots"]["outputs"] = dict(indices=ids, weights=routes)
        ops.append(route)
        y = emit(
            p + "experts",
            expert["op"],
            dict(hidden=x, ids=ids, routes=routes, lookup="external:lookup"),
            D,
            expert["params"],
            expert["weight_refs"],
        )
        streams = post(p + "ffn_post", inputs, y)
    mix = project("head_proj", streams, 4, "output_hc_fn.weight", "f32")
    head = emit(
        "head",
        "stream_readout4_checked",
        dict(streams=streams, mix=mix),
        D,
        dict(
            W=D,
            call_constants=dict(
                streams_elements=4 * D,
                mix_elements=4,
                scale_elements=1,
                base_elements=4,
                output_elements=D,
                width=D,
            ),
        ),
        dict(scale=weight("output_hc_scale.weight", [1]), base=weight("output_hc_base.weight", [4])),
    )
    project("logits", norm("final", head, "output_norm.weight"), V, "output.weight")
    graph["activation_bindings"] = {k: k for k in buffers}
    return graph, config, schema
