"""Bind one 2x2 patch group to the existing Pixtral encoder and projection."""

import json, subprocess
from math import prod
from version.v8.scripts.checked_vision_circuit_v8 import image_graph
from version.v8.scripts.vision_checkpoint_v8 import contract, _initializers
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph, dense_f32_loader


def vision(folder):
    graph = image_graph(
        "pixtral",
        height=28,
        width=28,
        patch=14,
        merge=2,
        channels=2048,
        heads=16,
        inner=6144,
        layers=30,
        output_width=3072,
        tokens=4,
        epsilon=1e-5,
        quarter=32,
        half=64,
        line=3072,
        separator=3072,
        stride=6144,
        padded_elements=6144,
        projected_rows=1,
        output_rows=1,
        output_elements=3072,
    )
    for node in graph.ops:
        if node["id"] == "groups":
            node["params"]["call_constants"].update(heads=2, channels=1024)
        if node["id"] == "gelu":
            node["kernel"] = "gelu_rows_tanh_checked_f32"
    folder.mkdir(exist_ok=True, parents=True)
    entries = []
    offset = 4096
    for name, (shape, _) in graph.weights.items():
        offset = (offset + 63) & ~63
        size = prod(shape) * 4
        entries.append(dict(name=name, shape=shape, dtype="F32", size=size, file_offset=offset))
        offset += size
    cfg = dict(
        model="pixtral",
        arch="pixtral",
        num_layers=1,
        embed_dim=2048,
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        intermediate_size=6144,
        context_length=4,
        max_seq_len=4,
        vocab_size=1,
    )
    path = folder / "circuit.json"
    path.write_text(json.dumps(graph.circuit))
    layout, *_ = compile_native_graph(
        folder,
        dict(template=graph.circuit, entries=entries, config=cfg, quant_summary={}),
        path,
        emit_object=True,
    )
    return graph, layout["memory"]


def build_image(folder, tensors):
    g, layout = vision(folder)
    spec = contract("pixtral")
    rgb = dict(image_mean=[0.48145466, 0.4578275, 0.40821073], image_std=[0.26862954, 0.26130258, 0.27577711])
    init, _ = _initializers(spec, rgb, {}, g, dict(W=2, T=4, D=128), 10000)
    init["v.token_embd.img_break"] = [0.0] * 3072
    aliases = {
        "v.patch_embd.weight": "vision_encoder.patch_conv.weight",
        "v.pre_ln.weight": "vision_encoder.ln_pre.weight",
        "mm.input_norm.weight": "pre_mm_projector_norm.weight",
        "mm.patch_merger.weight": "patch_merger.merging_layer.weight",
        "mm.1.weight": "vision_language_adapter.w_in.weight",
        "mm.2.weight": "vision_language_adapter.w_out.weight",
    }
    for i in range(30):
        for dst, src in zip(
            ("ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"),
            (
                "attention_norm",
                "ffn_norm",
                "attention.wq",
                "attention.wk",
                "attention.wv",
                "attention.wo",
                "feed_forward.w1",
                "feed_forward.w3",
                "feed_forward.w2",
            ),
            strict=True,
        ):
            aliases[f"v.blk.{i}.{dst}.weight"] = f"vision_encoder.transformer.layers.{i}.{src}.weight"
    with (folder / "arena.bin").open("wb") as out:
        out.truncate(layout["arena"]["total_size"])
        for item in layout["weights"]["entries"]:
            name = item["name"]
            sources = {}
            constants = {}
            path = None
            if name in init:
                constants[name] = init[name]
            else:
                path, offset, size, shape, dtype = tensors[aliases[name]]
                if dtype != "BF16" or size * 2 != item["size"]:
                    raise ValueError(name)
                axes = None
                if name == "v.patch_embd.weight":
                    axes = (0, 2, 3, 1)
                if name == "mm.patch_merger.weight":
                    shape, axes = (2048, 2, 1024, 4), (0, 1, 3, 2)
                sources[name] = offset, dtype, shape, axes
            loader = dense_f32_loader(path, {name: g.weights[name]}, constants, sources)
            (a,) = loader(name)
            if a.nbytes != item["size"]:
                raise ValueError(name)
            out.seek(item["abs_offset"])
            out.write(a.tobytes())
    obj = folder / "entry.o"
    fn = g.circuit["native_entry"]["function"]
    subprocess.run(["objcopy", "--keep-global-symbol=" + fn, folder / "generated.o", obj], check=True)
    ports = {i["name"]: i["abs_offset"] for i in layout["activations"]["buffers"]}
    return (
        obj,
        f"""extern int {fn}(uint8_t *,size_t);
static Model vision={{.run={fn},.size={layout["arena"]["total_size"]},.token={ports["input"]},.hidden={ports["output"]}}};
""",
    )
