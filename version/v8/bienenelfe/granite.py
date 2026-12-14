"""Generate the cached BF16 Granite 4.0 H Tiny inference schedule."""

from pathlib import Path
from math import prod


class Granite:
    vocab = 100352

    def __init__(self, doc):
        self.layers = tuple(doc["layer_types"])
        expected = dict(
            model_type="granitemoehybrid",
            hidden_size=1536,
            vocab_size=self.vocab,
            mamba_n_heads=48,
            mamba_d_head=64,
            mamba_d_state=128,
            mamba_d_conv=4,
            mamba_n_groups=1,
            mamba_expand=2,
            mamba_conv_bias=True,
            mamba_proj_bias=False,
            hidden_act="silu",
            attention_bias=False,
            attention_multiplier=1 / 128,
            embedding_multiplier=12,
            logits_scaling=6,
            residual_multiplier=0.22,
            num_attention_heads=12,
            num_key_value_heads=4,
            num_hidden_layers=40,
            position_embedding_type="nope",
            rms_norm_eps=1e-5,
            num_local_experts=64,
            num_experts_per_tok=6,
            intermediate_size=512,
            shared_intermediate_size=1024,
            tie_word_embeddings=True,
            normalization_function="rmsnorm",
        )
        for k, v in expected.items():
            if doc.get(k) != v:
                raise ValueError("unsupported Granite " + k)
        if (
            len(self.layers) != 40
            or self.layers.count("mamba") != 36
            or self.layers.count("attention") != 4
        ):
            raise ValueError("invalid Granite schedule")


def layout(c):
    yield "model.embed_tokens.weight", (c.vocab, 1536), "BF16"
    for i, kind in enumerate(c.layers):
        base = f"model.layers.{i}."
        yield base + "input_layernorm.weight", (1536,), "BF16"
        if kind == "mamba":
            for name, shape in [
                ("in_proj.weight", (6448, 1536)),
                ("conv1d.weight", (3328, 1, 4)),
                ("conv1d.bias", (3328,)),
                ("A_log", (48,)),
                ("dt_bias", (48,)),
                ("D", (48,)),
                ("norm.weight", (3072,)),
                ("out_proj.weight", (1536, 3072)),
            ]:
                yield base + "mamba." + name, shape, "BF16"
        else:
            for op, n in zip("qkvo", (1536, 512, 512, 1536)):
                yield base + "self_attn." + op + "_proj.weight", (n, 1536), "BF16"
        for name, shape in [
            ("post_attention_layernorm", (1536,)),
            ("block_sparse_moe.router.layer", (64, 1536)),
            ("block_sparse_moe.input_linear", (64, 1024, 1536)),
            ("block_sparse_moe.output_linear", (64, 1536, 512)),
            ("shared_mlp.input_linear", (2048, 1536)),
            ("shared_mlp.output_linear", (1536, 1024)),
        ]:
            yield base + name + ".weight", shape, "BF16"
    yield "model.norm.weight", (1536,), "BF16"


def emit(c, context):
    if type(context) != int or not 1 <= context <= 8192:
        raise ValueError("invalid context")
    sizes = ",".join(str(prod(shape)) for _, shape, _ in layout(c))
    schedule = ",".join(str(int(t == "attention")) for t in c.layers)
    header = f"#define CONTEXT {context}\nstatic const int sizes[]={{ {sizes} }};\nstatic const int attention[]={{ {schedule} }};\n"
    return header + Path(__file__).with_suffix(".h").read_text()
