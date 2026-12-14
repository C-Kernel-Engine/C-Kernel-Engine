"""Fixed-sequence reference lowering. One forward graph emits both C traversals."""

from dataclasses import dataclass
from pathlib import Path
import math


@dataclass(frozen=True)
class Config:
    n: int
    layers: tuple
    h: int
    kv: int
    d: int
    experts: int
    k: int
    m: int
    vocab: int
    theta: float
    eps: float
    window: int
    block: int
    qwen_moe: bool = False

    @classmethod
    def read(cls, doc):
        dense = doc["architectures"] == ["LlamaForCausalLM"]
        qwen = doc["architectures"] == ["Qwen3MoeForCausalLM"]
        if qwen:
            if (
                doc["model_type"] != "qwen3_moe"
                or not doc["norm_topk_prob"]
                or doc.get("use_sliding_window")
                or doc.get("rope_scaling")
                or doc.get("mlp_only_layers")
                or doc.get("decoder_sparse_step") != 1
                or not doc.get("use_qk_norm")
                or doc.get("qkv_bias")
                or doc.get("quantization_config")
            ):
                raise ValueError("unsupported Qwen3 MoE layout")
        elif dense:
            if (
                doc["model_type"] != "llama"
                or doc.get("rope_scaling")
                or doc.get("quantization_config")
            ):
                raise ValueError("unsupported dense projection or RoPE")
        else:
            quant = doc["quantization_config"]
            if (
                doc["architectures"] != ["Bienenelfe1ForCausalLM"]
                or doc["model_type"] != "bienenelfe1"
                or doc["norm_topk_prob"]
                or not doc["use_sliding_window"]
                or doc["moe_intermediate_size"]
                != doc["shared_expert_intermediate_size"]
                or quant["quant_method"] != "fp8"
                or quant["weight_block_size"] != [64, 64]
                or quant["activation_scheme"] != "dynamic"
                or doc["head_dtype"] != "float32"
            ):
                raise ValueError("unsupported sparse decoder configuration")
        if (
            doc["hidden_act"] != "silu"
            or doc["tie_word_embeddings"] != qwen
            or doc.get("attention_bias")
            or doc.get("mlp_bias")
            or doc.get("attention_dropout", 0)
        ):
            raise ValueError("unsupported activation, bias, dropout or weight tying")
        depth = doc["num_hidden_layers"]
        if type(depth) is not int or not 1 <= depth <= 128:
            raise ValueError("invalid layer count")
        types = ["full_attention"] * depth if dense or qwen else doc["layer_types"]
        if len(types) != depth or set(types) - {"full_attention", "sliding_attention"}:
            raise ValueError("invalid attention schedule")
        return cls(
            doc["hidden_size"],
            tuple(t == "sliding_attention" for t in types),
            doc["num_attention_heads"],
            doc["num_key_value_heads"],
            doc["head_dim"],
            0 if dense else doc["num_experts"],
            0 if dense else doc["num_experts_per_tok"],
            doc["intermediate_size" if dense else "moe_intermediate_size"],
            doc["vocab_size"],
            doc["rope_theta"],
            doc["rms_norm_eps"],
            1 if dense or qwen else doc["sliding_window"],
            1 if dense or qwen else 64,
            qwen,
        )

    def __post_init__(self):
        for x, limit in zip(
            (
                self.n,
                self.h,
                self.kv,
                self.d,
                self.m,
                self.vocab,
                self.window,
                self.block,
            ),
            (4096, 64, 64, 256, 8192, 160000, 262144, 128),
        ):
            if type(x) is not int or not 1 <= x <= limit:
                raise ValueError("unsafe extent")
        if (
            not 1 <= len(self.layers) <= 128
            or any(type(x) is not bool for x in self.layers)
            or (self.qwen_moe and (not self.experts or any(self.layers)))
            or self.h % self.kv
            or self.d % 2
            or type(self.experts) is not int
            or type(self.k) is not int
            or not (self.experts == self.k == 0 or 1 <= self.k <= self.experts <= 512)
            or any(
                x % self.block
                for x in (self.n, self.h * self.d, self.kv * self.d, self.m)
            )
            or not all(
                type(x) in (int, float) and math.isfinite(x) and x > 0
                for x in (self.eps, self.theta)
            )
        ):
            raise ValueError("invalid decoder geometry")


def parameters(c):
    """Names, shape and storage in native ABI order. Scale tensors follow their matrix."""
    n, m = c.n, c.m
    dense, fp = "BF16", "F8_E4M3" if c.experts and not c.qwen_moe else "BF16"
    yield "model.embed_tokens.weight", (c.vocab, n), dense
    yield "model.norm.weight", (n,), dense
    yield "lm_head.weight", (c.vocab, n), dense
    for i in range(len(c.layers)):
        p = f"model.layers.{i}."
        yield p + "input_layernorm.weight", (n,), dense
        yield p + "post_attention_layernorm.weight", (n,), dense
        for name, shape in zip(
            "qkvo", ((c.h * c.d, n), (c.kv * c.d, n), (c.kv * c.d, n), (n, c.h * c.d))
        ):
            yield p + "self_attn." + name + "_proj.weight", shape, fp
        if c.experts:
            yield p + "self_attn.q_norm.weight", (c.d,), dense
            yield p + "self_attn.k_norm.weight", (c.d,), dense
            if not c.qwen_moe:
                yield p + "post_attn_norm.weight", (n,), dense
                yield p + "post_ffn_norm.weight", (n,), dense
            yield p + "mlp.gate.weight", (c.experts, n), dense
            if not c.qwen_moe:
                yield p + "moe.router.expert_bias", (c.experts,), dense
        for j in range(c.experts + int(not c.qwen_moe)):
            stem = (
                ""
                if not c.experts
                else ("shared_experts." if j == c.experts else f"experts.{j}.")
            )
            for name, shape in zip(("gate", "up", "down"), ((m, n), (m, n), (n, m))):
                yield p + "mlp." + stem + name + "_proj.weight", shape, fp


def generate(c, tokens, context=0):
    if (
        type(context) is not int
        or not 0 <= context <= 8192
        or (context and tokens != 1)
    ):
        raise ValueError("invalid cache context")
    if type(tokens) is not int or not 1 <= tokens <= 1024:
        raise ValueError("reference sequence must contain 1..1024 tokens")
    sparse = bool(c.experts)
    sandwich = sparse and not c.qwen_moe
    base = 9 if c.qwen_moe else (12 if sparse else 6)
    dims = dict(
        QWEN=int(c.qwen_moe),
        T=tokens,
        N=c.n,
        H=c.h,
        KV=c.kv,
        D=c.d,
        M=c.m,
        V=c.vocab,
        L=len(c.layers),
        E=c.experts,
        K=c.k,
        BLOCK=c.block,
        WINDOW=c.window,
        BASE=base,
        STRIDE=base + 3 * (c.experts + int(not c.qwen_moe)),
    )
    fields, calls = {}, []

    def field(name, width):
        if name in fields:
            raise ValueError(name)
        fields[name] = width

    def op(fwd, rev):
        if not fwd or not rev:
            raise ValueError("missing derivative")
        calls.append((fwd, rev))

    def matrix(src, dst, slot, width):
        field(dst, width)
        prefix = f"linear(r,b+{slot},T,{fields[src]},{width},a->{src},a->{dst},"
        op(
            "CHECK(" + prefix + "NULL,NULL));",
            "CHECK(" + prefix + f"g->{src},g->{dst}));",
        )

    def norm(src, dst, slot, heads=1):
        field(dst, fields[src])
        prefix = f"norm(r,b+{slot},T*{heads},{fields[src]//heads},a->{src},a->{dst},"
        op(
            "CHECK(" + prefix + "NULL,NULL));",
            "CHECK(" + prefix + f"g->{src},g->{dst}));",
        )

    def add(x, y, dst):
        field(dst, c.n)
        op(
            f"for(int i=0;i<T*N;++i) a->{dst}[i]=a->{x}[i]+a->{y}[i];",
            f"for(int i=0;i<T*N;++i) {{ g->{x}[i]+=g->{dst}[i]; g->{y}[i]+=g->{dst}[i]; }}",
        )

    field("x", c.n)
    norm("x", "u", 0)
    for j, (name, heads) in enumerate(zip("qkv", (c.h, c.kv, c.kv))):
        matrix("u", name, 2 + j, heads * c.d)
        if name == "v":
            continue
        src = name
        if sparse:
            src = name + "n"
            norm(name, src, 6 + j, heads)
        field(name + "r", heads * c.d)
        rot = "local" if sandwich else "1"
        op(
            f"rotate(a->{src},a->{name}r,{heads},{rot},0,r->pos);",
            f"rotate(g->{name}r,g->{src},{heads},{rot},1,r->pos);",
        )
    field("att", c.h * c.d)
    op(
        "if(r->keys) cached_attention(r,local,a->qr,a->kr,a->v,a->att); else attention(local,a->qr,a->kr,a->v,a->att,NULL,NULL,NULL,NULL);",
        "attention(local,a->qr,a->kr,a->v,a->att,g->qr,g->kr,g->v,g->att);",
    )
    matrix("att", "o", 5, c.n)
    if sandwich:
        norm("o", "on", 8)
    add("x", "on" if sandwich else "o", "res")
    norm("res", "ff", 1)
    if sparse:
        matrix("ff", "z", 8 if c.qwen_moe else 10, c.experts)
        field("ids", c.k)
        field("gates", c.k)
    else:
        for name in ("z", "ids", "gates"):
            field(name, 1)
    field("mix", c.n)
    # Top-k is discrete. The expert adjoint includes the gate Jacobian at fixed selected IDs.
    f = "CHECK(route(r,b+11,a->z,a->ids,a->gates));" if sparse else ""
    prefix = "experts(r,b+BASE,a->ff,a->ids,a->gates,a->mix,"
    op(
        f + "CHECK(" + prefix + "NULL,NULL,NULL));",
        "CHECK(" + prefix + "g->ff,g->z,g->mix));",
    )
    if sandwich:
        norm("mix", "mixn", 9)
    add("res", "mixn" if sandwich else "mix", "out")
    root = Path(__file__).parent
    dims["MAX_COLS"] = max(c.vocab, c.m, c.h * c.d, c.experts)
    lines = [f"#define {k} {v}" for k, v in dims.items()]
    lines.extend(
        [
            f"#define EPS {float(c.eps)!r}",
            f"#define THETA {float(c.theta)!r}",
            (root / "kernels.h").read_text(),
            "static const int schedule[L]={"
            + ",".join(str(int(x)) for x in c.layers)
            + "};",
            "typedef struct {",
        ]
    )
    lines.extend(f"double {k}[T*{n}];" for k, n in fields.items())
    lines.extend(
        [
            "} Layer;",
            "static int block(Run *r, Layer *a, Layer *g) {",
            "int b=3+r->layer*STRIDE, local=schedule[r->layer];",
            "if (!g) {",
        ]
    )
    lines.extend(fwd for fwd, _ in calls)
    lines.append("} else {")
    lines.extend(rev for _, rev in reversed(calls))
    lines.extend(["}", "return 0;", "}", (root / "driver.h").read_text()])
    if context:
        lines.extend([f"#define CONTEXT {context}", (root / "decode.h").read_text()])
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Emit decoder C and its ordered weight ABI"
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--context", type=int, default=0)
    args = parser.parse_args()
    cfg = Config.read(json.loads(args.config.read_text()))
    source = generate(cfg, args.tokens, args.context)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.c").write_text(source)
    (args.output / "parameters.json").write_text(json.dumps(list(parameters(cfg))))
