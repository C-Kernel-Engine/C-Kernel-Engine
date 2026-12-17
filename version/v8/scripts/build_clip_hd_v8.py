"""Declare a single-crop class-token encoder and local/global HD image projection."""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port, select_contiguous_panel32


def single_crop(side=336, patch=14, c=1024, heads=16, inner=4096, depth=23, width=3072):
    if not all(type(n) is int and n > 0 for n in (side, patch, c, heads, inner, depth, width)):
        raise ValueError("invalid grid dimensions")
    if side % (2 * patch) or c % heads or side > 512 or c > 1024 or patch > 64:
        raise ValueError("unsupported patch geometry")
    grid = side // patch
    t = grid**2 + 1
    g = Graph("clip_hd", t, c, heads, inner)
    g.buffers["input"]["shape"] = [side**2, 3]

    def shape(name, rows, cols):
        g.buffers[name] = {"shape": [rows, cols]}

    def project(name, source, k, n, key, rows=t):
        g.project(name, source, k, n, key, rows=rows)
        if n % 32 == 0:
            select_contiguous_panel32(g.ops[-1])
            g.weight(key + ".weight", n // 32, 2, k, 16)

    def prepend(name, source, key, a, b):
        g.op(
            name,
            "concat_flat_f32_checked",
            "prepend_weight_flat_f32_checked",
            {"right": source},
            a + b,
            {
                "left_elements": a,
                "right_elements": b,
                "output_elements": a + b,
                "a": a,
                "b": b,
                "total": a + b,
            },
            refs={"left": g.weight(key, a)},
            A=a,
            B=b,
            TOTAL=a + b,
        )

    def windows(name, source, size, tile, channels):
        n = (size // tile) ** 2
        k = tile * tile * channels
        provider = "spatial_window_layout_f32_checked"
        g.op(
            name,
            provider,
            provider,
            {"input": source},
            k,
            {
                "input_elements": n * k,
                "output_elements": n * k,
                "height": size,
                "width": size,
                "window_h": tile,
                "window_w": tile,
                "heads": 1,
                "channels": channels,
                "unpack": 0,
            },
            IR=size**2,
            IC=channels,
            OR=n,
            OC=k,
        )
        shape(name, n, k)

    project("pixels", "external:input", 3, 3, "rgb", side**2)
    windows("windows", "pixels", side, patch, 3)
    g.project("patches", "windows", 3 * patch**2, c, "v.patch_embd", rows=t - 1)
    op = g.ops[-1]
    op.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
    del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
    del g.weights["v.patch_embd.bias"]
    prepend("tokens", "patches", "v.class_embd", c, (t - 1) * c)
    shape("tokens", t, c)
    g.op(
        "position",
        "add_rows_checked",
        "add_weight_vector_checked_f32",
        {"left": "tokens"},
        c,
        dict.fromkeys(("left_elements", "right_elements", "output_elements", "elements"), t * c),
        refs={"right": g.weight("v.position_embd.weight", t * c)},
        N=t * c,
    )
    g.norm("pre", "position", c, "v.pre_ln")
    previous = "pre"
    for i in range(depth):
        p = f"layer{i}_"
        k = f"v.blk.{i}."
        g.norm(p + "attn_norm", previous, c, k + "ln1")
        for r in "qkv":
            project(p + r, p + "attn_norm", c, c, k + "attn_" + r)
        g.op(
            p + "context",
            "attention_full_token_major_checked",
            "attention_full_token_major_f32_checked",
            {"query": p + "q", "key": p + "k", "value": p + "v"},
            c,
            {
                **{"attention_" + r + "_elements": t * c for r in ("query", "key", "value", "output")},
                "attention_tokens": t,
                "attention_heads": heads,
                "attention_head_dim": c // heads,
            },
            T=t,
            H=heads,
            D=c // heads,
        )
        project(p + "out", p + "context", c, c, k + "attn_out")
        g.add(p + "skip", previous, p + "out", c)
        g.norm(p + "norm", p + "skip", c, k + "ln2")
        project(p + "fc1", p + "norm", c, inner, k + "ffn_down")
        g.op(
            p + "gate",
            "channel_scale_rows_checked",
            "channel_scale_rows_checked_f32",
            {"input": p + "fc1"},
            inner,
            {
                "input_elements": t * inner,
                "input_stride": inner,
                "scale_elements": inner,
                "output_elements": t * inner,
                "output_stride": inner,
                "rows": t,
                "channels": inner,
            },
            refs={"scale": g.weight("quick_gelu.scale", inner)},
            R=t,
            C=inner,
        )
        g.op(
            p + "act",
            "sigmoid_gate_rows_checked",
            "sigmoid_gate_rows_checked_f32",
            {"input": p + "fc1", "gate": p + "gate"},
            inner,
            dict.fromkeys(("input_elements", "gate_elements", "output_elements", "elements"), t * inner),
            N=t * inner,
        )
        project(p + "fc2", p + "act", inner, c, k + "ffn_up")
        previous = p + "sum"
        g.add(previous, p + "skip", p + "fc2", c)

    # The selected hidden state is before the last block and before the final LayerNorm.
    def slice_rows(name, source, rows, k, n, start):
        g.op(
            name,
            "column_slice_f32_checked",
            "column_slice_f32_checked",
            {"input": source},
            n,
            {
                "input_elements": rows * k,
                "output_elements": rows * n,
                "r": rows,
                "c": k,
                "n": n,
                "start": start,
            },
            R=rows,
            C=k,
            N=n,
            START=start,
        )

    slice_rows("spatial", previous, 1, t * c, (t - 1) * c, c)
    shape("spatial", t - 1, c)
    windows("merged", "spatial", grid, 2, c)
    r = grid // 2
    d = 4 * c
    line = r * d
    slice_rows("lines", "merged", r, line, line, 0)
    shape("lines", r, line)
    size = r * (line + d)
    g.op(
        "local",
        "feature_concat_broadcast_rows",
        "feature_concat_weight_rows_f32",
        {"input": "lines"},
        line + d,
        {
            "concat_input_elements": r * line,
            "concat_input_stride": line,
            "concat_feature_elements": d,
            "concat_output_elements": size,
            "concat_output_stride": line + d,
            "concat_rows": r,
            "concat_input_channels": line,
            "concat_feature_channels": d,
            "concat_output_channels": line + d,
        },
        refs={"feature": g.weight("v.sub_gn", d)},
        T=r,
        C=line,
        S=d,
        N=line + d,
    )
    shape("local", r, line + d)
    # A single native-size square crop has identical local and global pixels.
    prepend("global_view", "local", "v.glb_gn", d, size)
    shape("global_view", r * (r + 1) + 1, d)
    n = 2 * r * (r + 1) + 1
    g.op(
        "combined",
        "concat_flat_f32_checked",
        "concat_flat_f32_checked",
        {"left": "local", "right": "global_view"},
        d,
        {
            "left_elements": size,
            "right_elements": size + d,
            "output_elements": n * d,
            "a": size,
            "b": size + d,
            "total": n * d,
        },
        A=size,
        B=size + d,
        TOTAL=n * d,
    )
    shape("combined", n, d)
    project("hidden", "combined", d, width, "mm.0", n)
    g.op(
        "activated",
        "gelu",
        "gelu_rows_erf_checked_f32",
        {"input": "hidden"},
        width,
        {
            "gelu_input_elements": n * width,
            "gelu_input_stride": width,
            "gelu_output_elements": n * width,
            "gelu_output_stride": width,
            "gelu_scratch_elements": n * width,
            "gelu_rows": n,
            "gelu_channels": width,
        },
        M=n,
        C=width,
        Q=n * width,
    )
    shape("activated", n, width)
    project("output", "activated", width, width, "mm.2", n)
    g.circuit["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "ports": {key: execution_port(g.circuit, key) for key in ("input", "output")},
        "properties": {"height": side, "width": side, "format": "rgb8"},
        "entries": {"encode": g.circuit["native_entry"]["function"]},
    }
    return g.finish()


def compile_hd(folder, path, *, target_isa="portable"):
    """Load the class-token HD GGUF layout with two learned separators."""
    import math
    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGUFReader,
        read_gguf_directory,
        validate_gguf_payload,
    )
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph, dense_f32_loader

    with path.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise ValueError("expected GGUF v3")
        n = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), n, None)
        validate_gguf_payload(
            tensors, base, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
        )
        expected = {
            "image_size": 336,
            "patch_size": 14,
            "embedding_length": 1024,
            "block_count": 24,
            "feed_forward_length": 4096,
            "attention.head_count": 16,
        }
        if (
            meta.get("clip.projector_type") != "mlp"
            or meta.get("clip.use_gelu") is not False
            or any(meta.get("clip.vision." + k) != v for k, v in expected.items())
            or not math.isclose(meta["clip.vision.attention.layer_norm_epsilon"], 1e-5, rel_tol=1e-6)
        ):
            raise ValueError("unsupported class-token encoder geometry")
        for i in range(23):
            for norm, alt in (("ln1", "attn_norm"), ("ln2", "ffn_norm")):
                for suffix in ("weight", "bias"):
                    name = f"v.blk.{i}.{alt}.{suffix}"
                    if name not in tensors:
                        continue
                    parts = []
                    for item in (tensors[name], tensors[f"v.blk.{i}.{norm}.{suffix}"]):
                        if item.dims != (1024,) or item.ggml_type != 0:
                            raise ValueError(f"invalid norm alias {name}")
                        stream.seek(base + item.offset)
                        parts.append(stream.read(4096))
                    if parts[0] != parts[1]:
                        raise ValueError(f"conflicting norm alias {name}")

    mean, std = (meta["clip.vision.image_" + field] for field in ("mean", "std"))
    if len(mean) != 3 or len(std) != 3 or min(std) <= 0 or not all(map(math.isfinite, [*mean, *std])):
        raise ValueError("invalid RGB statistics")
    constants = {
        "rgb.weight": [[1 / (255 * std[i]) if i == j else 0 for j in range(3)] for i in range(3)],
        "rgb.bias": [-a / b for a, b in zip(mean, std)],
        "quick_gelu.scale": [1.702] * 4096,
    }
    g = single_crop()
    sources = {}
    for name, (shape, _) in g.weights.items():
        if name in constants:
            continue
        info = tensors[name]
        source = tuple(reversed(info.dims))
        axes = None
        required = {
            "v.patch_embd.weight": (1024, 3, 14, 14),
            "v.position_embd.weight": (577, 1024),
            "v.sub_gn": (1, 1, 1, 4096),
            "v.glb_gn": (1, 1, 4096),
        }.get(name, tuple(shape))
        if len(shape) == 4:
            panels, halves, inputs, lanes = shape
            required = (panels * halves * lanes, inputs)
        if info.ggml_type not in (0, 1) or source != required:
            raise ValueError(f"invalid encoder tensor {name}")
        if name == "v.patch_embd.weight":
            axes = (0, 2, 3, 1)
        elif len(shape) == 4:
            source = (panels, halves, lanes, inputs)
            axes = (0, 1, 3, 2)
        elif source != tuple(shape):
            axes = tuple(range(len(source)))
        sources[name] = (base + info.offset, ("<f4", "<f2")[info.ggml_type], source, axes)
    folder.mkdir(parents=True, exist_ok=True)
    return compile_checked_weight_graph(
        folder,
        g.circuit,
        None,
        g.weights,
        weight_loader=dense_f32_loader(path, g.weights, constants, sources),
        target_isa=target_isa,
    )


def export_encoder(folder, projector, decoder, target_isa):
    import json
    from version.v8.scripts.compile_checked_bundle_v8 import export_image_arena

    cfg = json.loads((decoder / "config.json").read_text())
    if cfg.get("model_type") != "phi3" or cfg.get("hidden_size") != 3072:
        raise ValueError("expected the 3072-channel HD decoder")
    placeholder = "<|placeholder1|>"
    chat = cfg.get("chat_contract")
    markers = chat.get("template_markers") if isinstance(chat, dict) else None
    if not isinstance(markers, list) or markers.count(placeholder) != 1:
        raise ValueError("decoder chat contract must declare the HD image placeholder")
    _, arena, view, _ = compile_hd(folder, projector, target_isa=target_isa)
    export_image_arena(
        folder,
        decoder,
        3072,
        arena,
        view,
        {"placeholder": placeholder, "placeholder_id": 32002, "end": "", "end_id": None},
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("projector", "decoder", "folder"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--target-isa", default="portable")
    args = parser.parse_args()
    export_encoder(args.folder, args.projector, args.decoder, args.target_isa)
