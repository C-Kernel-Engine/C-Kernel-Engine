"""Lower the pinned Edge weights to a fixed batch-one FP32 CPU replay graph."""

import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHARDS = (
    "d13c1a427218baf7b7d365098c0f5496c0e5e6a6bf662836b8eebbe7eb7cfe7f",
    "cfe424a7320ce729cd927b5ceaab4323a62443b50f461a2f5c0dd0b10634e0b5",
)


def load(model):
    """Verify both original shards and declare their in-memory FP32 panel layouts."""
    weights, arrays = {}, []
    for index, digest in enumerate(SHARDS):
        path = model / f"{index:05d}.safetensors"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"wrong checkpoint shard {path}")
            f.seek(0)
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        layout = []
        offset = 0
        for name, desc in header.items():
            if desc["dtype"] != "BF16" or name in weights:
                raise ValueError(name)
            shape = tuple(desc["shape"])
            # Pad the vision MLP up to the native provider's output panel width.
            physical = tuple(4320 if n == 4304 else n for n in shape)
            packed = len(shape) == 2 and name not in {
                "vlm.model.language_model.embed_tokens.weight",
                "vlm.model.visual.embeddings.position_embedding.weight",
                "expert.action_out_proj.weight",
            }
            if packed and physical[0] % 32:
                raise ValueError(name)
            weights[name] = (shape, f"(w{index}+{offset}UL)")
            layout.append((desc["data_offsets"][0] // 2, shape, physical, packed))
            offset += math.prod(physical)
        arrays.append((path, size + 8, offset, layout))
    return weights, arrays


def lower(weights):
    used = set()
    lines = []

    def ref(name, *dims):
        shape, address = weights[name]
        if shape != dims:
            raise ValueError(f"{name}: expected {dims}, got {shape}")
        used.add(name)
        return address

    def linear(key, src, dst, k, n, bias=True, rows="m"):
        w = ref(key + ".weight", n, k)
        b = ref(key + ".bias", n) if bias else "zeros"
        op = "READOUT" if n == 2 else "LINEAR"
        k, n = (4320 if v == 4304 else v for v in (k, n))
        lines.append(f"{op}({src}, {w}, {b}, {dst}, {rows}, {k}, {n});")

    def norm(key, src, dst, width, bias=False, eps="1e-5f"):
        w = ref(key + ".weight", width)
        b = ref(key + ".bias", width) if bias else "NULL"
        lines.append(f"normalize({src}, {w}, {b}, {dst}, m, {width}, {eps});")

    def stack(prefix, layers, width, inner, vision=False):
        attention = 1152 if vision else 2048
        kv = 1152 if vision else 1024
        for layer in range(layers):
            base = f"{prefix}.layers.{layer}."
            norm(
                base + ("layer_norm1" if vision else "input_layernorm"),
                "x",
                "a",
                width,
                vision,
                "1e-6f" if vision else "1e-5f",
            )
            key = base + "self_attn."
            for role in "qkv":
                linear(key + role + "_proj", "a", role, width, attention if role == "q" else kv, vision)
            if vision:
                lines.append("attention(q,k,v,b,scores,m,0,72,16,0);")
            else:
                lines.append(f"cache_step(s, {layer}, m, prefix, causal);")
            linear(key + ("out_proj" if vision else "o_proj"), "b", "a", attention, width, vision)
            lines.append(f"add(x,a,m*{width});")
            norm(
                base + ("layer_norm2" if vision else "post_attention_layernorm"),
                "x",
                "a",
                width,
                vision,
                "1e-6f" if vision else "1e-5f",
            )
            linear(base + "mlp.fc1", "a", "ff", width, inner, vision)
            lines.append(
                f"activate(ff,m*{4320 if vision else inner},{'GELU_TANH' if vision else 'RELU2'});"
            )
            linear(base + "mlp.fc2", "ff", "a", inner, width, vision)
            lines.append(f"add(x,a,m*{width});")

    def finish(name):
        sections[name] = "\n".join(lines)
        lines.clear()

    sections = {}
    visual = "vlm.model.visual."
    linear(visual + "embeddings.patch_embedding", "a", "x", 768, 1152)
    pos = ref(visual + "embeddings.position_embedding.weight", 256, 1152)
    lines.append(f"position(x,{pos},height,width);")
    stack(visual + "encoder", 27, 1152, 4304, True)
    norm(visual + "post_layernorm", "x", "a", 1152, True, "1e-6f")
    norm("vlm.model.projector.norm", "a", "x", 1152, True, "1e-6f")
    linear("vlm.model.projector.linear_fc1", "x", "ff", 4608, 11520, rows="m/4")
    lines.append("activate(ff,m/4*11520,GELU);")
    linear("vlm.model.projector.linear_fc2", "ff", "destination", 11520, 2048, rows="m/4")
    finish("VISION")
    text = "vlm.model.language_model"
    sections["TABLE"] = ref(text + ".embed_tokens.weight", 135168, 2048)
    stack(text, 28, 2048, 9216)
    lines.append("if (!logits) return 0;\nx += (m-1)*2048; m=1;")
    norm(text + ".norm", "x", "a", 2048)
    linear("vlm.lm_head", "a", "logits", 2048, 135168, False)
    finish("TEXT")
    trunk = "expert.action_in_proj.encoder.trunk."
    for i in (0, 3):
        linear(trunk + str(i), "x", "a", 512 if i else 60, 512)
        lines.append("activate(a,m*512,SILU);")
        norm(trunk + str(i + 2), "a", "x", 512)
    linear(trunk + "6", "x", "a", 512, 512)
    norm("expert.action_in_proj.norm", "a", "x", 512, True)
    stack("expert.expert", 28, 512, 3840)
    norm("expert.expert.norm", "x", "a", 512)
    linear("expert.action_out_proj", "a", "velocity", 512, 2)
    finish("EXPERT")
    if used != weights.keys():
        raise ValueError(f"unconsumed tensors {weights.keys() - used}")
    return sections


def compile_graph(weights, folder):
    provider = json.loads(
        (HERE.parent / "kernel_maps/linear_rows_panel32_checked_f32.json").read_text()
    )["impl"]
    if provider["function"] != "ck_linear_rows_panel32_checked":
        raise ValueError("incompatible FP32 projection provider")
    readout = json.loads((HERE.parent / "kernel_maps/linear_rows_checked_f32.json").read_text())["impl"]
    if readout["function"] != "linear_rows_checked_f32":
        raise ValueError("incompatible action readout provider")
    declarations = provider["c_declaration"] + "\n" + readout["c_declaration"]
    sources = sorted(set(provider["sources"] + readout["sources"]))
    source = (HERE / "replay.c.in").read_text()
    for key, value in {**lower(weights), "DECL": declarations}.items():
        marker = "@" + key + "@"
        if source.count(marker) != 1:
            raise ValueError(marker)
        source = source.replace(marker, value)
    path = folder / "generated.c"
    path.write_text(source)
    library = folder / "generated.so"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "-I",
            HERE,
            "-I",
            ROOT / "include",
            "-Wl,-z,defs",
            path,
            *(ROOT / s for s in sources),
            "-lm",
            "-pthread",
            "-o",
            library,
        ],
        check=True,
    )
    return library
