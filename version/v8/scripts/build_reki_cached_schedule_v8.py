"""Generate the first register pass and action-only REKI continuation in one arena."""

from copy import deepcopy

from version.v8.scripts.build_reki_flow_step_v8 import build_circuit as flow_step

ROLES = ("cos", "sin")


def build_circuit(steps, actions, *, register_rows, prior_rows, source_rows, **geometry):
    if type(steps) is not int or not 2 <= steps <= 10 or type(register_rows) is not int or register_rows < 1:
        raise ValueError("the cached schedule needs registers and two or more Euler steps")
    first, config, weights = flow_step(
        actions, register_rows=register_rows, prior_rows=prior_rows, source_rows=source_rows, **geometry,
    )
    remaining, after_config, after_weights = flow_step(
        actions, register_rows=0, prior_rows=prior_rows + register_rows, source_rows=source_rows, **geometry,
    )
    if weights != after_weights:
        raise ValueError("cached REKI steps must use the same weights")

    graph = deepcopy(first)
    graph["name"] = "reki_cached_schedule"
    entry = graph["native_entry"]["function"] = "ck_reki_cached_schedule"
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    graph["activation_buffers"] = {}
    graph["activation_bindings"] = {}
    dtypes = config["activation_buffer_dtypes"]
    config["activation_buffer_dtypes"] = {}

    def buffer(name, shape, dtype="bf16"):
        desc = {"shape": shape}
        if graph["activation_buffers"].setdefault(name, desc) != desc:
            raise ValueError(f"conflicting cached schedule buffer shape: {name}")
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
        return name

    def emit(name, provider, inputs, shape, params):
        buffer(name, shape)
        ops.append({
            "id": name, "op": provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {"out": name}},
            "params": params,
        })
        return name

    def slice_rows(name, source, start, count):
        rows, width = graph["activation_buffers"][source]["shape"]
        source = "external:" + source if source in external else source
        return emit(name, "slice_bf16_checked", {"input": source}, [count, width], {
            "N": count * width, "S": rows * width, "call_constants": {
                "input_elements": rows * width, "offset": start * width, "elements": count * width,
            },
        })

    def concatenate(name, left, right, width):
        l_rows = graph["activation_buffers"][left.removeprefix("external:")]["shape"][0]
        r_rows = graph["activation_buffers"][right]["shape"][0]
        size = {"left": l_rows * width, "right": r_rows * width, "out": (l_rows + r_rows) * width}
        return emit(name, "concat_features_bf16_checked", {"left": left, "right": right},
                    [l_rows + r_rows, width], {
                        "R": 1, "A": size["left"], "B": size["right"], "C": size["out"],
                        "call_constants": {
                            "rows": 1, **{k + "_width": v for k, v in size.items()},
                            **{k + "_elements": v for k, v in size.items()},
                        },
                    })

    # The prefill has all rows. Its external buffers retain their public names.
    initial = first["block_types"]["block"]["body"]["ops"]
    external = {
        src.removeprefix("external:")
        for op in initial for src in op["graph_slots"]["inputs"].values()
        if src.startswith("external:")
    }

    def initial_name(name):
        return name if name in external and not name.endswith("modulation") else "step_0." + name

    for name, spec in first["activation_buffers"].items():
        buffer(initial_name(name), spec["shape"], dtypes[name])
    for node in initial:
        op = deepcopy(node)
        op["id"] = "step_0." + op["id"]
        slots = op["graph_slots"]
        slots["inputs"] = {
            port: ("external:" + initial_name(ref.removeprefix("external:"))
                   if ref.startswith("external:") else initial_name(ref))
            for port, ref in slots["inputs"].items()
        }
        slots["outputs"] = {port: initial_name(ref) for port, ref in slots["outputs"].items()}
        ops.append(op)

    # Window-local rotary tables for later steps combine past and current register positions.
    wire = {name: "external:" + name for name in ("dt", "vlm", "source_cos", "source_sin")}
    for region in ("self", "cross"):
        for item in ROLES:
            name = f"{region}_{item}"
            wire[name] = slice_rows(f"continuation_{name}", name, register_rows, actions)
    rotary_pairs = geometry["rotary_dim"] // 2
    for item in ROLES:
        name = f"prior_{item}"
        current = slice_rows(f"current_{item}", f"self_{item}", 0, register_rows)
        wire[name] = concatenate(f"cached_{name}", "external:" + name, current, rotary_pairs) if prior_rows else current
    for key in ("self_ranges", "cross_ranges"):
        wire[key] = "external:" + buffer(f"continuation_{key}", [actions, 4], "i32")

    width = geometry["width"]
    source_aliases = {}
    for layer in range(geometry["layers"]):
        prefix = f"layers.{layer}."
        for kind, tail in (("k", "k_norm"), ("v", "v_proj")):
            tag = prefix + "self_attn."
            current = slice_rows(f"current_{kind}_{layer}", initial_name(tag + tail), 0, register_rows)
            name = tag + f"prior_{kind}"
            wire[name] = concatenate(f"memory_{kind}_{layer}", "external:" + name, current, width) if prior_rows else current
        for suffix in ("k_proj", "k_norm", "k_rot", "v_proj"):
            name = prefix + "cross_attn." + suffix
            source_aliases[name] = initial_name(name)

    templates = remaining["block_types"]["block"]["body"]["ops"]
    # All other nodes are data-dependent on action inputs or the step's modulation.
    # Prior-key rotation is also fixed after the first step.
    reuse = dict(source_aliases)
    for node in templates:
        if node["id"].endswith(".self_attn.prior_rot"):
            reuse[node["id"]] = "step_1." + node["id"]

    for index in range(1, steps):
        def name(ref):
            return reuse.get(ref, f"step_{index}." + ref)

        for key, spec in remaining["activation_buffers"].items():
            if key not in wire and key != "latent" and key not in source_aliases:
                buffer(name(key), spec["shape"], after_config["activation_buffer_dtypes"][key])

        def bind(ref):
            if ref.startswith("external:"):
                key = ref.removeprefix("external:")
                if key == "latent":
                    return f"step_{index - 1}.next_latent"
                return wire.get(key, "external:" + name(key))
            return name(ref)

        for template in templates:
            key = template["id"]
            if key in source_aliases or (index > 1 and key in reuse):
                continue
            op = deepcopy(template)
            op["id"] = name(key)
            slots = op["graph_slots"]
            slots["inputs"] = {port: bind(ref) for port, ref in slots["inputs"].items()}
            slots["outputs"] = {port: name(ref) for port, ref in slots["outputs"].items()}
            ops.append(op)

    exports = graph["execution_exports"]
    for port, spec in exports["ports"].items():
        if port == "next_latent":
            spec["buffer"] = f"step_{steps - 1}.next_latent"
        elif port.startswith("register_"):
            spec["buffer"] = initial_name(spec["buffer"])
    exports["entries"] = {"schedule": entry}
    exports["properties"]["steps"] = steps
    return graph, config, weights
