"""Bounded FP32 T5, asymmetric video DiT and causal video decoder circuits.

Rows are time-major, then spatial, then channel. Checkpoint kernels retain
their original OI(T)HW layout. Padding tokens are removed before lowering.
"""

import json
from functools import cache
from pathlib import Path

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


@cache
def operation(kernel):
    path = Path(__file__).resolve().parents[1] / "kernel_maps" / (kernel + ".json")
    return json.loads(path.read_text())["op"]


class Circuit:
    def __init__(self, name, width, heads, inner, rows):
        self.compact = False
        self.width, self.heads, self.inner, self.rows = width, heads, inner, rows
        self.graph = projection_graph(1, 1, 1)
        self.graph["name"] = name
        self.graph["native_entry"]["function"] = "ck_" + name
        self.buffers = self.graph["activation_buffers"] = {}
        self.graph["activation_bindings"] = {}
        self.ops = self.graph["block_types"]["block"]["body"]["ops"] = []
        self.weights = {}
        self.int_inputs = set()
        self.sizes = {}

    def input(self, key, count):
        self.buffers[key] = {"shape": [count]}
        self.graph["activation_bindings"][key] = key
        self.sizes["external:" + key] = count
        return "external:" + key

    def weight(self, name, *shape, dtype="F32"):
        desc = (list(shape), dtype)
        if self.weights.setdefault(name, desc) != desc:
            raise ValueError("inconsistent weight " + name)
        return name

    def emit(self, kernel, inputs, n, dims, constants, weights=None):
        name = f"row_{len(self.ops)}"
        self.buffers[name] = {"shape": [n]}
        self.sizes[name] = n

        op = {
            "id": name,
            "op": operation(kernel),
            "kernel": kernel,
            "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {"output": name}},
            "params": dict(**dims, call_constants=constants),
        }
        if weights:
            op["weight_refs"] = weights
        self.ops.append(op)
        return name

    def tensor(self, op, count, inputs, **dims):
        constants = {k + "_elements": self.sizes[v] for k, v in inputs.items()}
        return self.emit(
            op + "_f32_checked",
            inputs,
            count,
            {k.upper(): v for k, v in dims.items()},
            dict(**dims, **constants, output_elements=count),
        )

    def lookup(self, key, ids, rows, vocab, width):
        self.int_inputs.add(ids)
        x = self.emit(
            "audio_text_embedding_token_major_f32",
            {"ids": self.input(ids, rows)},
            rows * width,
            {"T": rows, "V": vocab, "C": width},
            {
                "id_elements": rows,
                "table_elements": vocab * width,
                "vocabulary": vocab,
                "channels": width,
                "table_stride": width,
                "output_elements": rows * width,
                "tokens": rows,
                "output_stride": width,
            },
            {"table": self.weight(key, vocab, width)},
        )
        self.buffers[x]["shape"] = [rows, width]
        return x

    def span(self, x, start, n, rows=1):
        c = self.sizes[x] // rows
        if start < 0 or start + n > c:
            raise ValueError("slice outside tensor")
        return self.tensor(
            "column_slice", rows * n, {"input": x}, r=rows, c=c, n=n, start=start
        )

    def cat(self, x, y):
        a, b = self.sizes[x], self.sizes[y]
        return self.tensor(
            "concat_flat", a + b, {"left": x, "right": y}, a=a, b=b, total=a + b
        )

    def linear(self, x, key, rows, out, bias=True):
        if rows <= 0 or out <= 0 or self.sizes[x] % rows:
            raise ValueError("invalid projection shape")
        k = self.sizes[x] // rows
        if self.compact:
            stage = (k + rows) * out
            return self.emit(
                "linear_rows_bf16_weight_checked_f32",
                {"input": x}, rows * out,
                {"M": rows, "K": k, "N": out, "X": stage},
                dict(linear_rows=rows, linear_input_channels=k, linear_output_channels=out,
                     linear_input_elements=rows*k, linear_weight_elements=k*out,
                     linear_bias_elements=out, linear_output_elements=rows*out, stage_elements=stage),
                {"weight": self.weight(key + ".weight", out, k, dtype="BF16"),
                 "bias": self.weight(key + ".bias" if bias else f"zeros_{out}", out)},
            )
        name = f"row_{len(self.ops)}"
        op = linear(name, x, name, k, out, rows, key)
        self.weight(key + ".weight", out, k)
        op["weight_refs"]["bias"] = self.weight(
            key + ".bias" if bias else f"zeros_{out}", out
        )
        self.buffers[x.removeprefix("external:")]["shape"] = [rows, k]
        self.buffers[name] = {"shape": [rows, out]}
        self.sizes[name] = rows * out
        self.ops.append(op)
        return name

    def pair(self, kernel, inputs):
        (n,) = {self.sizes[x] for x in inputs.values()}
        return self.emit(
            kernel,
            inputs,
            n,
            {"N": n},
            dict(elements=n, output_elements=n, **{k + "_elements": n for k in inputs}),
        )

    def add(self, x, y):
        return self.pair("add_rows_checked_f32", {"left": x, "right": y})

    def silu(self, x):
        return self.tensor("silu_flat", self.sizes[x], {"input": x}, n=self.sizes[x])

    def rms(self, x, c, key=None, eps=1e-6):
        n = self.sizes[x]
        return self.emit(
            "rmsnorm_f32_square_f64_sum_rows_checked",
            {"input": x},
            n,
            {"R": n // c, "C": c, "eps": eps},
            {
                "input_elements": n,
                "input_stride": c,
                "gamma_elements": c,
                "output_elements": n,
                "output_stride": c,
                "rows": n // c,
                "width": c,
            },
            {"gamma": self.weight(key or f"ones_{c}", c)},
        )

    def norm(self, x, r, c):
        self.buffers[x]["shape"] = [r, c]
        n = r * c
        output = self.emit(
            "layernorm_rows_checked_param_epsilon_f32",
            {"input": x},
            n,
            {"M": r, "C": c, "Q": n + 2 * r, "epsilon": 1e-6},
            {
                "norm_input_elements": n,
                "norm_output_elements": n,
                "norm_input_stride": c,
                "norm_output_stride": c,
                "norm_gamma_elements": c,
                "norm_beta_elements": c,
                "norm_scratch_elements": n + 2 * r,
                "norm_rows": r,
                "norm_channels": c,
            },
            {
                "gamma": self.weight(f"ones_{c}", c),
                "beta": self.weight(f"zeros_{c}", c),
            },
        )

        self.buffers[output]["shape"] = [r, c]
        return output

    def attend(self, q, k, v, h, d):
        n, m = self.sizes[q], self.sizes[k]
        r, s = n // (h * d), m // (h * d)
        return self.emit(
            "attention_cross_token_major_checked_f32",
            {"query": q, "key": k, "value": v},
            n,
            {"Q": r, "S": s, "H": h, "D": d, "X": n + s},
            {
                "query_elements": n,
                "key_elements": m,
                "value_elements": m,
                "output_elements": n,
                "scratch_elements": n + s,
                "query_tokens": r,
                "memory_tokens": s,
                "heads": h,
                "head_dim": d,
            },
        )

    def config(self):
        return {
            "num_layers": 1,
            "embed_dim": self.width,
            "num_heads": self.heads,
            "num_kv_heads": self.heads,
            "head_dim": self.width // self.heads,
            "intermediate_size": self.inner,
            "context_length": self.rows,
            "max_seq_len": self.rows,
            "activation_buffer_dtypes": {
                k: "i32" if k in self.int_inputs else "fp32" for k in self.buffers
            },
        }

    def finish(self, x):
        self.output = x
        self.graph["activation_bindings"] = {k: k for k in self.buffers}
        return self


def text_encoder(rows):
    if type(rows) != int or not 1 <= rows <= 256:
        raise ValueError("invalid text length")
    g = Circuit("t5_encoder", 4096, 64, 10240, rows)
    x = g.lookup("shared.weight", "ids", rows, 32128, 4096)
    bias = g.lookup(
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
        "buckets",
        rows * rows,
        32,
        64,
    )
    for i in range(24):
        p = f"encoder.block.{i}.layer."
        h = g.rms(x, 4096, p + "0.layer_norm.weight")
        q, k, v = [
            g.linear(h, p + "0.SelfAttention." + op, rows, 4096, False) for op in "qkv"
        ]
        a = g.tensor(
            "attention_additive_bias",
            rows * 4096,
            {"query": q, "key": k, "value": v, "bias": bias},
            r=rows,
            h=64,
            d=64,
        )
        x = g.add(x, g.linear(a, p + "0.SelfAttention.o", rows, 4096, False))
        h = g.rms(x, 4096, p + "1.layer_norm.weight")
        f = p + "1.DenseReluDense."
        a, b = [g.linear(h, f + "wi_" + str(j), rows, 10240, False) for j in range(2)]
        y = g.tensor(
            "gelu_tanh_mul", rows * 10240, {"gate": a, "up": b}, n=rows * 10240
        )
        x = g.add(x, g.linear(y, f + "wo", rows, 4096, False))
    return g.finish(g.rms(x, 4096, "encoder.final_layer_norm.weight"))


def geometry(t, h, w):
    if (
        any(type(x) != int or x <= 0 for x in (t, h, w))
        or h % 2
        or w % 2
        or t * h * w > 4096
    ):
        raise ValueError("invalid latent grid")


def denoiser(t, h, w, s, *, guided=False, compact=False):
    geometry(t, h, w)
    if type(s) != int or not 1 <= s <= 256:
        raise ValueError("invalid text length")
    g = Circuit("asymmetric_video_dit", 3072, 24, 8192, t * h * w // 4 + s)
    g.compact = compact
    r = t * h * w // 4
    z = g.input("latent", r * 48)
    text = g.input("text", s * 4096)
    time = g.input("time_features", 256)
    angles = g.input("angles", r * 3072)
    dt = g.input("delta", 1)
    pooled = g.tensor("mean_rows", 4096, {"input": text}, r=s, c=4096)
    p = "time_embed."
    q = g.linear(pooled, p + "pooler.to_q", 1, 4096)
    kv = g.linear(g.cat(pooled, text), p + "pooler.to_kv", s + 1, 8192)
    k, v = [g.span(kv, j * 4096, 4096, s + 1) for j in range(2)]
    pooled = g.linear(g.attend(q, k, v, 8, 512), p + "pooler.to_out", 1, 3072)
    time = g.linear(
        g.silu(g.linear(time, p + "timestep_embedder.linear_1", 1, 3072)),
        p + "timestep_embedder.linear_2",
        1,
        3072,
    )
    cond = g.silu(g.add(time, pooled))
    y = g.linear(text, p + "caption_proj", s, 1536)
    patches = g.tensor(
        "video_space_to_depth",
        r * 48,
        {"input": z},
        t=t,
        h=h // 2,
        w=w // 2,
        c=12,
        u=1,
        p=2,
    )
    x = g.linear(patches, "patch_embed.proj", r, 3072)

    def scaled(x, scale, c):
        n = g.sizes[x]
        return g.tensor(
            "adaptive_scale_rows", n, {"input": x, "scale": scale}, r=n // c, c=c
        )

    def modulate(x, scales, c):
        return scaled(g.rms(x, c), g.span(scales, 0, c), c)

    def residual(x, y, scales, index, c):
        n = g.sizes[x]
        return g.tensor(
            "adaptive_residual_rows",
            n,
            {
                "input": g.rms(y, c),
                "scale": g.span(scales, index * c, c),
                "residual": x,
            },
            r=n // c,
            c=c,
        )

    def update(x, a, m, p, context, rows, c):
        x = residual(
            x,
            g.linear(
                a, p + "attn1." + ("to_add_out" if context else "to_out.0"), rows, c
            ),
            m,
            1,
            c,
        )
        f = p + ("ff_context." if context else "ff.")
        inner = c * 8 // 3
        h = g.linear(
            modulate(x, g.span(m, 2 * c, c), c),
            f + "net.0.proj",
            rows,
            2 * inner,
            False,
        )
        ffn = g.pair(
            "silu_mul_rows_checked_f32",
            {"gate": g.span(h, inner, inner, rows), "up": g.span(h, 0, inner, rows)},
        )
        return residual(x, g.linear(ffn, f + "net.2", rows, c, False), m, 3, c)

    for i in range(48):
        p = f"transformer_blocks.{i}."
        m = g.linear(cond, p + "norm1.linear", 1, 12288)
        mc = g.linear(
            cond,
            p + "norm1_context." + ("linear_1" if i == 47 else "linear"),
            1,
            1536 if i == 47 else 6144,
        )
        a, b = modulate(x, m, 3072), modulate(y, mc, 1536)
        qkv = []
        for op in "qkv":
            att = p + "attn1."
            va = g.linear(a, att + "to_" + op, r, 3072, False)
            vb = g.linear(b, att + "add_" + op + "_proj", s, 3072, False)
            if op != "v":
                va = g.rms(va, 128, att + "norm_" + op + ".weight", 1e-5)
                vb = g.rms(vb, 128, att + "norm_added_" + op + ".weight", 1e-5)
                va = g.tensor(
                    "rotary_pairs",
                    r * 3072,
                    {"input": va, "angles": angles},
                    n=r * 3072,
                )
            qkv.append(g.cat(va, vb))
        out = g.attend(*qkv, 24, 128)
        x = update(x, g.span(out, 0, r * 3072), m, p, False, r, 3072)
        if i != 47:
            y = update(y, g.span(out, r * 3072, s * 3072), mc, p, True, s, 1536)
    m = g.linear(cond, "norm_out.linear", 1, 6144)
    x = g.tensor(
        "scale_shift_rows",
        r * 3072,
        {
            "input": scaled(g.norm(x, r, 3072), g.span(m, 0, 3072), 3072),
            "scale": g.input("unit", 3072),
            "shift": g.span(m, 3072, 3072),
        },
        r=r,
        c=3072,
    )
    v = g.linear(x, "proj_out", r, 48)
    v = g.tensor(
        "video_depth_to_space",
        r * 48,
        {"input": v},
        t=t,
        h=h // 2,
        w=w // 2,
        c=12,
        u=1,
        p=2,
    )
    g.velocity = v
    if guided:
        v = g.emit(
            "diffusion_guidance_f32_checked",
            {
                "conditional": v,
                "unconditional": g.input("negative", r * 48),
                "scale": g.input("guidance", 1),
            },
            r * 48,
            {"N": r * 48},
            {"elements": r * 48, "scale_elements": 1},
        )
    return g.finish(
        g.tensor(
            "euler_update",
            r * 48,
            {"input": z, "velocity": v, "step": dt},
            n=r * 48,
            one=1,
        )
    )


def decoder(t, h, w):
    geometry(t, h, w)
    g = Circuit("causal_video_decoder", 768, 1, 768, t * h * w)
    n = t * h * w
    x = g.tensor(
        "scale_shift_rows",
        n * 12,
        {
            "input": g.input("latent", n * 12),
            "scale": g.input("std", 12),
            "shift": g.input("mean", 12),
        },
        r=n,
        c=12,
    )
    x = g.linear(x, "decoder.conv_in", n, 768)
    for name, count, c, u, out in [
        ("block_in", 3, 768, 0, 0),
        ("up_blocks.0", 6, 768, 3, 512),
        ("up_blocks.1", 4, 512, 2, 256),
        ("up_blocks.2", 3, 256, 1, 128),
        ("block_out", 3, 128, 0, 0),
    ]:
        prefix = "decoder." + name + "."
        for i in range(count):
            p = prefix + f"resnets.{i}."
            residual = x
            for j in (1, 2):
                key = p + f"norm{j}.norm_layer."
                x = g.emit(
                    "frame_group_norm_f32_checked",
                    {"input": x},
                    n * c,
                    {"T": t, "S": h * w, "G": 32, "D": c // 32},
                    {
                        "input_elements": n * c,
                        "gamma_elements": c,
                        "beta_elements": c,
                        "output_elements": n * c,
                        "t": t,
                        "s": h * w,
                        "g": 32,
                        "d": c // 32,
                    },
                    {
                        "gamma": g.weight(key + "weight", c),
                        "beta": g.weight(key + "bias", c),
                    },
                )
                cols = g.tensor(
                    "causal_replicate_volume_columns",
                    n * c * 27,
                    {"input": g.silu(x)},
                    t=t,
                    h=h,
                    w=w,
                    c=c,
                    k=3,
                )
                x = g.linear(cols, p + f"conv{j}.conv", n, c)
            x = g.add(residual, x)
        if u:
            x = g.linear(x, prefix + "proj", n, out * u * 4)
            x = g.tensor(
                "video_depth_to_space",
                n * out * u * 4,
                {"input": x},
                t=t,
                h=h,
                w=w,
                c=out,
                u=u,
                p=2,
            )
            t, h, w, n = t * u, h * 2, w * 2, n * u * 4
    x = g.linear(g.silu(x), "decoder.proj_out", n, 3)
    return g.finish(g.span(x, 5 * h * w * 3, (t - 5) * h * w * 3))
