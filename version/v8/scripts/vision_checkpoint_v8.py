"""Bind dense GGUF checkpoint declarations to checked image circuits at compile time."""

import json
import math

from version.v8.scripts import checked_vision_circuit_v8 as vision


def contract(name):
    if not name.isidentifier():
        raise ValueError("invalid circuit name")
    spec = json.loads((vision.V8 / "circuits/vision/checkpoints" / (name + ".json")).read_text())
    fields = {
        "schema",
        "circuit",
        "required",
        "grid",
        "position",
        "rgb",
        "fill",
        "layouts",
        "aliases",
        "extra_tensors",
    }
    if (
        spec.keys() - {"panel32"} != fields
        or spec["schema"] != "cke.vision.checkpoint.v1"
        or spec["circuit"] != name
        or spec["extra_tensors"] not in ("allow", "reject")
    ):
        raise ValueError("invalid image checkpoint declaration")
    return spec


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def grid_graph(spec, height, width, patch, channels, heads, inner, layers, output, merge, epsilon):
    if any(
        type(n) is not int or n <= 0
        for n in (height, width, patch, channels, heads, inner, layers, output, merge)
    ):
        raise ValueError("positive integer geometry required")
    if max(height, width) > 512 or channels > 1024 or max(merge, patch) > 64:
        raise ValueError("resolution exceeds spatial window provider limits")
    if channels % heads or height % (patch * merge) or width % (patch * merge):
        raise ValueError("incomplete patch, merge group or rotary head")
    if not _number(epsilon) or epsilon <= 0:
        raise ValueError("invalid normalization epsilon")
    h, w = height // patch, width // patch
    rows, cols = h // merge, w // merge
    pos = spec["position"]
    layout = spec["grid"]["layout"]
    if layout == "row_breaks" and pos["type"] == "rotary_2d":
        if channels % (heads * 4):
            raise ValueError("incomplete rotary head")
        stride = (cols + 1) * output
        geometry = dict(
            tokens=h * w,
            epsilon=epsilon,
            quarter=channels // heads // 4,
            half=channels // heads // 2,
            line=cols * output,
            separator=output,
            stride=stride,
            padded_elements=rows * stride,
            projected_rows=rows * cols,
            output_rows=rows * (cols + 1) - 1,
            output_elements=rows * stride - output,
        )
    elif layout == "local_global" and pos["type"] == "learned":
        if height != width or merge != 2 or pos["prefix_tokens"] != 1:
            raise ValueError("unsupported patch geometry")
        tokens = h * w + pos["prefix_tokens"]
        group = channels * merge**2
        local = rows * (cols + 1)
        total = 2 * local + 1
        geometry = dict(
            tokens=tokens,
            patch_elements=h * w * channels,
            norm_scratch=tokens * (channels + 2),
            line=cols * group,
            stride=(cols + 1) * group,
            separator=group,
            local_elements=local * group,
            global_elements=(local + 1) * group,
            global_rows=local + 1,
            combined_elements=total * group,
            projected_rows=total,
            output_rows=total,
        )
    else:
        raise ValueError("incompatible position and grid layout")
    return vision.image_graph(
        spec["circuit"],
        height=height,
        width=width,
        patch=patch,
        merge=merge,
        channels=channels,
        heads=heads,
        inner=inner,
        layers=layers,
        output_width=output,
        **geometry,
    )


def _initializers(spec, cfg, meta, graph, dims, theta):
    rgb = spec["rgb"]
    mean, std, scale = cfg[rgb["mean"]], cfg[rgb["std"]], rgb["scale"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(map(_number, [*mean, *std, scale]))
        or min(std) <= 0
        or scale <= 0
    ):
        raise ValueError("invalid RGB statistics")
    values = {
        rgb["weight"]: [[1 / (scale * std[i]) if i == j else 0 for j in range(3)] for i in range(3)],
        rgb["bias"]: [-m / s for m, s in zip(mean, std)],
    }
    for name, value in spec["fill"].items():
        if not _number(value) or name in values or len(graph.weights[name][0]) != 1:
            raise ValueError("invalid vector initializer")
        values[name] = [value] * graph.weights[name][0][0]
    pos = spec["position"]
    layouts = dict(spec["layouts"])
    if pos["type"] == "learned":
        if theta is not None or pos["weight"] in layouts:
            raise ValueError("conflicting learned position contract")
        layouts[pos["weight"]] = {"source": ["T", "C"]}
    elif pos["type"] == "rotary_2d":
        base = meta.get(pos["base"], theta)
        if not _number(base) or base <= 0:
            raise ValueError("missing or invalid rotary base, specify --rope-theta")
        if theta is not None and (not _number(theta) or theta != base):
            raise ValueError("rotary base conflicts with the projector metadata")
        if sorted(a["coordinate"] for a in pos["axes"]) != ["column", "row"]:
            raise ValueError("expected both rotary coordinates")
        for index, axis in enumerate(pos["axes"]):
            coordinate = ("row", "column").index(axis["coordinate"])
            values[axis["positions"]] = [divmod(t, dims["W"])[coordinate] for t in range(dims["T"])]
            values[axis["frequencies"]] = [base ** (-j / dims["D"]) for j in range(index * 2, dims["D"], 4)]
    else:
        raise ValueError("unknown position contract")
    if len(values) != 2 + len(spec["fill"]) + (4 if pos["type"] == "rotary_2d" else 0):
        raise ValueError("duplicate initializer target")
    if not values.keys() <= graph.weights.keys():
        raise ValueError("unbound checkpoint initializer")
    if not layouts.keys() <= graph.weights.keys() or layouts.keys() & values.keys():
        raise ValueError("unbound or conflicting checkpoint layout")
    return values, layouts


def _source(name, target, info, base, rule, dims):
    if rule.keys() - {"source", "reshape", "axes"}:
        raise ValueError(f"invalid tensor transform for {name}")
    expected = tuple(vision._extent(d, dims) for d in rule.get("source", target))
    physical = tuple(vision._extent(d, dims) for d in rule.get("reshape", expected))
    axes = tuple(rule.get("axes", range(len(physical))))
    if (
        info.ggml_type not in (0, 1)
        or tuple(reversed(info.dims)) != expected
        or math.prod(expected) != math.prod(physical)
        or math.prod(physical) != math.prod(target)
        or any(type(i) is not int for i in axes)
        or sorted(axes) != list(range(len(physical)))
    ):
        raise ValueError(f"invalid encoder tensor or permutation for {name}")
    return base + info.offset, ("<f4", "<f2")[info.ggml_type], physical, axes if rule else None


def bind_sources(spec, graph, cfg, meta, tensors, base, dims, theta=None):
    constants, layouts = _initializers(spec, cfg, meta, graph, dims, theta)
    if tensors.keys() & constants.keys():
        raise ValueError("checkpoint shadows initialized tensor")
    if spec["extra_tensors"] == "reject" and tensors.keys() - graph.weights.keys():
        raise ValueError("unexpected tensor in checkpoint")
    sources = {}
    for name, (shape, _) in graph.weights.items():
        if name in constants:
            continue
        if name not in tensors:
            raise ValueError(f"missing encoder tensor {name}")
        symbols = dims
        rule = layouts.get(name, {})
        if len(shape) == 4 and "panel32" in spec:
            if rule or shape[1] != 2 or shape[-1] != 16:
                raise ValueError("invalid panel32 layout")
            symbols = dict(zip("ABKD", shape))
            rule = spec["panel32"]
        sources[name] = _source(name, shape, tensors[name], base, rule, symbols)
    return constants, sources


def _aliases(stream, aliases, tensors, base, channels, layers):
    for i in range(layers):
        for alias, original in aliases.items():
            for suffix in ("weight", "bias"):
                name = f"v.blk.{i}.{alias}.{suffix}"
                if name not in tensors:
                    continue
                parts = []
                for key in (name, f"v.blk.{i}.{original}.{suffix}"):
                    item = tensors.get(key)
                    if not item or item.dims != (channels,) or item.ggml_type != 0:
                        raise ValueError(f"invalid norm alias {name}")
                    stream.seek(base + item.offset)
                    parts.append(stream.read(channels * 4))
                if parts[0] != parts[1]:
                    raise ValueError(f"conflicting norm alias {name}")


def compile_checkpoint(name, folder, path, *, size=None, theta=None, target_isa="portable", composition=None):
    from version.v8.scripts.convert_gguf_to_bump_v8 import (
        GGUFReader,
        read_gguf_directory,
        validate_gguf_payload,
    )
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph, dense_f32_loader

    spec = contract(name)
    grid = spec["grid"]
    with path.open("rb") as stream:
        reader = GGUFReader(stream)
        if stream.read(4) != b"GGUF" or reader.u32() != 3:
            raise ValueError("expected GGUF v3")
        count = reader.u64()
        meta, tensors, base = read_gguf_directory(reader, reader.u64(), count, None)
        validate_gguf_payload(
            tensors, base, meta.get("general.alignment", 32), reader.file_size(), require_known_sizes=True
        )
        for key, expected in spec["required"].items():
            actual = meta.get(key)
            if type(expected) is float:
                matches = _number(actual) and math.isclose(actual, expected, rel_tol=1e-6)
            else:
                matches = type(actual) is type(expected) and actual == expected
            if not matches:
                raise ValueError(f"unsupported checkpoint metadata {key}")
        cfg = {k[12:]: v for k, v in meta.items() if k.startswith("clip.vision.")}
        limit = cfg["image_size"]
        if grid["size"] == "fixed" and size is None:
            height = width = limit
        elif grid["size"] == "requested" and size is not None:
            height, width = size
        else:
            raise ValueError("incompatible image size contract")
        if max(height, width) > limit:
            raise ValueError("image exceeds configured resolution")
        patch, channels, heads = cfg["patch_size"], cfg["embedding_length"], cfg["attention.head_count"]
        merge = grid["merge"]
        if isinstance(merge, str):
            merge = cfg[merge]
        output = grid["output_width"]
        if isinstance(output, str):
            if output not in tensors or len(tensors[output].dims) != 1:
                raise ValueError("missing output width tensor")
            (output,) = tensors[output].dims
        if type(grid["skip_last_layers"]) is not int or grid["skip_last_layers"] < 0:
            raise ValueError("invalid excluded layer count")
        depth = cfg["block_count"] - grid["skip_last_layers"]
        graph = grid_graph(
            spec,
            height,
            width,
            patch,
            channels,
            heads,
            cfg["feed_forward_length"],
            depth,
            output,
            merge,
            cfg["attention.layer_norm_epsilon"],
        )
        _aliases(stream, spec["aliases"], tensors, base, channels, depth)
    dims = dict(C=channels, P=patch, M=merge, T=graph.rows, D=channels // heads, W=width // patch)
    constants, sources = bind_sources(spec, graph, cfg, meta, tensors, base, dims, theta)
    if composition is not None:
        graph.circuit["execution_exports"]["properties"]["visual_prefix"] = composition
    load = dense_f32_loader(path, graph.weights, constants, sources)
    folder.mkdir(parents=True, exist_ok=True)
    return compile_checked_weight_graph(
        folder, graph.circuit, None, graph.weights, weight_loader=load, target_isa=target_isa
    )
