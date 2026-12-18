"""Declare a fixed-resolution RGB patch encoder using checked v8 operations."""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port


def patch_encoder(height, width, patch, channels, heads, inner, layers, output, merge, epsilon):
    """RGB samples are in [0,255]. The output includes separators between image rows."""
    if any(
        type(n) is not int or n <= 0
        for n in (height, width, patch, channels, heads, inner, layers, output, merge)
    ):
        raise ValueError("positive integer geometry required")
    if max(height, width) > 512 or channels > 1024 or max(merge, patch) > 64:
        raise ValueError("resolution exceeds spatial window provider limits")
    if channels % (heads * 4) or height % (patch * merge) or width % (patch * merge):
        raise ValueError("incomplete patch, merge group or rotary head")
    h, w = height // patch, width // patch
    t, d = h * w, channels // heads
    g = Graph("pixtral", t, channels, heads, inner)
    g.buffers["input"]["shape"] = [height * width, 3]

    def project(name, source, k, n, key, rows=t):
        g.project(name, source, k, n, key, rows=rows)
        op = g.ops[-1]
        op.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
        del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
        del g.weights[key + ".bias"]

    def tiles(name, source, y, x, size, c):
        rows, cols = (y // size) * (x // size), c * size * size
        kernel = "spatial_window_layout_f32_checked"
        g.op(
            name,
            kernel,
            kernel,
            {"input": source},
            cols,
            {
                "input_elements": rows * cols,
                "output_elements": rows * cols,
                "height": y,
                "width": x,
                "window_h": size,
                "window_w": size,
                "heads": 1,
                "channels": c,
                "unpack": 0,
            },
            IR=y * x,
            IC=c,
            OR=rows,
            OC=cols,
        )
        g.buffers[name]["shape"] = [rows, cols]

    def norm(name, source, key):
        g.op(
            name,
            "rmsnorm_rows_checked",
            "rmsnorm_rows_checked_f32",
            {"input": source},
            channels,
            {
                "input_elements": t * channels,
                "input_stride": channels,
                "gamma_elements": channels,
                "output_elements": t * channels,
                "output_stride": channels,
                "rows": t,
                "width": channels,
            },
            refs={"gamma": g.weight(key + ".weight", channels)},
            R=t,
            C=channels,
            eps=epsilon,
        )

    g.project("normalized", "external:input", 3, 3, "rgb", rows=height * width)
    tiles("patches", "normalized", height, width, patch, 3)
    project("embedded", "patches", patch * patch * 3, channels, "v.patch_embd")
    norm("pre", "embedded", "v.pre_ln")
    q = d // 4
    for axis in ("y", "x"):
        outputs = {f: axis + f for f in ("sine", "cosine")}
        for name in outputs.values():
            g.buffers[name] = {"shape": [t, q]}
        g.ops.append(
            {
                "id": axis + "_tables",
                "op": "sinusoidal_constant_tables_checked",
                "kernel": "sinusoidal_constant_tables_f32_checked",
                "returns_status": True,
                "graph_slots": {"inputs": {}, "outputs": outputs},
                "weight_refs": {
                    "positions": g.weight(axis + ".positions", t),
                    "frequencies": g.weight(axis + ".frequencies", q),
                },
                "params": {
                    "R": t,
                    "C": q,
                    "scale": 1.0,
                    "call_constants": {
                        "sinusoid_position_elements": t,
                        "sinusoid_frequency_elements": q,
                        "sinusoid_sine_elements": t * q,
                        "sinusoid_cosine_elements": t * q,
                        "sinusoid_rows": t,
                        "sinusoid_columns": q,
                    },
                },
            }
        )
    for name in ("sine", "cosine"):
        g.op(
            name,
            "concat_feature_rows_checked",
            "concat_feature_rows_checked_f32",
            {"left": "y" + name, "right": "x" + name},
            2 * q,
            {
                "left_elements": t * q,
                "right_elements": t * q,
                "output_elements": t * 2 * q,
                "rows": t,
                "left_width": q,
                "right_width": q,
                "width": 2 * q,
            },
            R=t,
            L=q,
            C=q,
            J=2 * q,
        )
    previous = "pre"
    for layer in range(layers):
        p, key = f"block{layer}_", f"v.blk.{layer}."
        norm(p + "ln1", previous, key + "ln1")
        for role in "qkv":
            project(p + role, p + "ln1", channels, channels, key + "attn_" + role)
        for role in "qk":
            g.op(
                p + role + "_rot",
                "rope_pairwise_rows_checked",
                "rope_pairwise_rows_f32_checked",
                {"input": p + role, "cosine": "cosine", "sine": "sine"},
                channels,
                {
                    "rotation_input_elements": t * channels,
                    "rotation_table_elements": t * 2 * q,
                    "rotation_output_elements": t * channels,
                    "rotation_tokens": t,
                    "rotation_heads": heads,
                    "rotation_head_dim": d,
                },
                T=t,
                H=heads,
                D=d,
            )
        g.op(
            p + "context",
            "attention_full_token_major_checked",
            "attention_full_token_major_f32_checked",
            {"query": p + "q_rot", "key": p + "k_rot", "value": p + "v"},
            channels,
            {
                **{"attention_" + r + "_elements": t * channels for r in ("query", "key", "value", "output")},
                "attention_tokens": t,
                "attention_heads": heads,
                "attention_head_dim": d,
            },
            T=t,
            H=heads,
            D=d,
        )
        project(p + "out", p + "context", channels, channels, key + "attn_out")
        g.add(p + "skip", previous, p + "out", channels)
        norm(p + "ln2", p + "skip", key + "ln2")
        for role in ("gate", "up"):
            project(p + role, p + "ln2", channels, inner, key + "ffn_" + role)
        g.op(
            p + "act",
            "silu_mul_rows_checked",
            "silu_mul_rows_checked_f32",
            {"gate": p + "gate", "up": p + "up"},
            inner,
            dict.fromkeys(("gate_elements", "up_elements", "output_elements", "elements"), t * inner),
            N=t * inner,
        )
        project(p + "down", p + "act", inner, channels, key + "ffn_down")
        previous = p + "sum"
        g.add(previous, p + "skip", p + "down", channels)
    norm("post", previous, "mm.input_norm")
    tiles("groups", "post", h, w, merge, channels)
    rows, cols = h // merge, w // merge
    n = rows * cols
    project("merged", "groups", channels * merge * merge, channels, "mm.patch_merger", n)
    project("hidden", "merged", channels, output, "mm.1", n)
    g.op(
        "gelu",
        "gelu",
        "gelu_rows_erf_checked_f32",
        {"input": "hidden"},
        output,
        {
            "gelu_input_elements": n * output,
            "gelu_input_stride": output,
            "gelu_output_elements": n * output,
            "gelu_output_stride": output,
            "gelu_scratch_elements": n * output,
            "gelu_rows": n,
            "gelu_channels": output,
        },
        M=n,
        C=output,
        Q=n * output,
    )
    g.buffers["gelu"]["shape"] = [n, output]
    project("projected", "gelu", output, output, "mm.2", n)
    g.op(
        "lines",
        "column_slice_f32_checked",
        "column_slice_f32_checked",
        {"input": "projected"},
        cols * output,
        {
            "input_elements": n * output,
            "output_elements": n * output,
            "r": rows,
            "c": cols * output,
            "n": cols * output,
            "start": 0,
        },
        R=rows,
        C=cols * output,
        N=cols * output,
        START=0,
    )
    g.buffers["lines"]["shape"] = [rows, cols * output]
    stride = (cols + 1) * output
    g.op(
        "padded",
        "feature_concat_broadcast_rows",
        "feature_concat_weight_rows_f32",
        {"input": "lines"},
        stride,
        {
            "concat_input_elements": n * output,
            "concat_input_stride": cols * output,
            "concat_feature_elements": output,
            "concat_output_elements": rows * stride,
            "concat_output_stride": stride,
            "concat_rows": rows,
            "concat_input_channels": cols * output,
            "concat_feature_channels": output,
            "concat_output_channels": stride,
        },
        refs={"feature": g.weight("v.token_embd.img_break", output)},
        T=rows,
        C=cols * output,
        S=output,
        N=stride,
    )
    g.buffers["padded"]["shape"] = [rows, stride]
    total = rows * stride - output
    g.op(
        "output",
        "column_slice_f32_checked",
        "column_slice_f32_checked",
        {"input": "padded"},
        total,
        {
            "input_elements": rows * stride,
            "output_elements": total,
            "r": 1,
            "c": rows * stride,
            "n": total,
            "start": 0,
        },
        R=1,
        C=rows * stride,
        N=total,
        START=0,
    )
    g.buffers["output"]["shape"] = [n + rows - 1, output]
    g.circuit["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "ports": {key: execution_port(g.circuit, key) for key in ("input", "output")},
        "properties": {"height": height, "width": width, "format": "rgb8"},
        "entries": {"encode": g.circuit["native_entry"]["function"]},
    }
    return g.finish()


def compile_encoder(folder, path, height, width, *, rope_theta=None):
    """Convert a dense Pixtral projector GGUF and compile the checked native entry."""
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
        count = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), count, None)
        validate_gguf_payload(
            tensors, base, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
        )
    if meta.get("clip.projector_type") != "pixtral" or meta.get("clip.use_silu") is not True:
        raise ValueError("expected Pixtral with SiLU")
    cfg = {k[12:]: v for k, v in meta.items() if k.startswith("clip.vision.")}
    if max(height, width) > cfg["image_size"]:
        raise ValueError("image exceeds configured resolution")
    patch, merge = cfg["patch_size"], cfg["spatial_merge_size"]
    channels, heads = cfg["embedding_length"], cfg["attention.head_count"]
    (output,) = tensors["v.token_embd.img_break"].dims
    g = patch_encoder(
        height,
        width,
        patch,
        channels,
        heads,
        cfg["feed_forward_length"],
        cfg["block_count"],
        output,
        merge,
        cfg["attention.layer_norm_epsilon"],
    )
    # The input transform is a fixed three-channel affine projection.
    mean, std = cfg["image_mean"], cfg["image_std"]
    theta = meta.get("clip.rope.freq_base", rope_theta)
    if theta is None:
        raise ValueError("missing rotary base, specify --rope-theta from the vision configuration")
    if rope_theta is not None and rope_theta != theta:
        raise ValueError("rotary base conflicts with the projector metadata")
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(map(math.isfinite, [*mean, *std, theta]))
        or min(std) <= 0
        or theta <= 0
    ):
        raise ValueError("invalid RGB statistics or rotary base")
    constants = {
        "rgb.weight": [[1 / (255 * std[i]) if i == j else 0 for j in range(3)] for i in range(3)],
        "rgb.bias": [-m / s for m, s in zip(mean, std)],
    }
    h, w = height // patch, width // patch
    d = channels // heads
    for i, axis in enumerate("yx"):
        constants[axis + ".positions"] = [divmod(t, w)[i] for t in range(h * w)]
        constants[axis + ".frequencies"] = [theta ** (-j / d) for j in range(i * 2, d, 4)]
    sources = {}
    for name in tensors:
        if name not in g.weights or name in constants:
            raise ValueError(f"unexpected tensor: {name}")
        info = tensors[name]
        shape = tuple(reversed(info.dims))
        if info.ggml_type not in (0, 1):
            raise ValueError(f"{name}: expected F32 or F16")
        expected = tuple(g.weights[name][0])
        tile = {"v.patch_embd.weight": patch, "mm.patch_merger.weight": merge}.get(name)
        source = (channels, 3, patch, patch) if name == "v.patch_embd.weight" else expected
        if shape != source:
            raise ValueError(f"{name}: expected {source}, got {shape}")
        axes = None
        if tile:
            # Store channel-first convolution columns in HWC window order.
            shape = (shape[0], math.prod(shape[1:]) // (tile * tile), tile, tile)
            axes = (0, 2, 3, 1)
        sources[name] = (base + info.offset, ("<f4", "<f2")[info.ggml_type], shape, axes)
    load = dense_f32_loader(path, g.weights, constants, sources)
    folder.mkdir(parents=True, exist_ok=True)
    return compile_checked_weight_graph(folder, g.circuit, None, g.weights, weight_loader=load)


def export_encoder(folder, projector, decoder, height, width, *, rope_theta=None):
    """Persist a fresh arena for the stdlib session host, with the decoder identity."""
    import hashlib
    import json
    from server.vision_bundle import sha

    config = json.loads((decoder / "config.json").read_text())
    if config.get("model_type") != "mistral3":
        raise ValueError("expected a mistral3 decoder")
    _, arena, view, _ = compile_encoder(folder, projector, height, width, rope_theta=rope_theta)
    if view("output").shape[1] != config["hidden_size"]:
        raise ValueError("incompatible decoder embedding width")
    with (folder / "arena.bin").open("wb") as stream:
        stream.write(arena)
    profile = {
        "arena": hashlib.sha256(arena).hexdigest(),
        "decoder": {file: sha(decoder / file) for file in ("config.json", "libmodel.so", "weights.bump")},
        "identity": sha(folder / "build-identity.json"),
        "placeholder": "[IMG]",
        "end": "[IMG_END]",
        "placeholder_id": 10,
        "end_id": 13,
    }
    (folder / "image.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("projector", "decoder", "folder"):
        parser.add_argument(key, type=Path)
    for key in ("height", "width"):
        parser.add_argument("--" + key, type=int, required=True)
    parser.add_argument("--rope-theta", type=float, help="vision rotary base for exports missing this field")
    args = parser.parse_args()
    export_encoder(args.folder, args.projector, args.decoder, args.height, args.width, rope_theta=args.rope_theta)
