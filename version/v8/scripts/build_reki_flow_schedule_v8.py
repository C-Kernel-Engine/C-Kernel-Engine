"""Declare a bounded Euler schedule in one generated native entry and arena."""

from copy import deepcopy

from version.v8.scripts.build_reki_flow_step_v8 import build_circuit as flow_step


def build_circuit(steps, *args, **kwargs):
    if type(steps) is not int or not 1 <= steps <= 10:
        raise ValueError("unsupported flow schedule length")
    step, config, weights = flow_step(*args, **kwargs)
    graph = deepcopy(step)
    graph["name"] = "reki_flow_schedule"
    entry = graph["native_entry"]["function"] = "ck_reki_flow_schedule"
    source = step["block_types"]["block"]["body"]["ops"]
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    graph["activation_buffers"] = {}
    graph["activation_bindings"] = {}
    dtypes = config["activation_buffer_dtypes"]
    config["activation_buffer_dtypes"] = {}
    modulations = {
        ref.removeprefix("external:")
        for op in source
        for ref in op["graph_slots"]["inputs"].values()
        if ref.startswith("external:") and ref.endswith("modulation")
    }
    external = {
        ref.removeprefix("external:")
        for op in source
        for ref in op["graph_slots"]["inputs"].values()
        if ref.startswith("external:")
    } - modulations

    # These checked step operations are pure. VLM projections and rotation of
    # prior registers depend only on observation inputs and shared weights.
    fixed = external - {"latent"}
    reusable_outputs = set()
    once = set()
    for op in source:
        slots = op["graph_slots"]
        if all(ref.removeprefix("external:") in fixed for ref in slots["inputs"].values()):
            once.add(op["id"])
            produced = slots["outputs"].values()
            fixed.update(produced)
            reusable_outputs.update(produced)

    for index in range(steps):
        def name(ref):
            if ref in external or ref in reusable_outputs:
                return ref
            return f"step_{index}." + ref

        for key, spec in step["activation_buffers"].items():
            target = name(key)
            graph["activation_buffers"][target] = spec
            graph["activation_bindings"][target] = target
            config["activation_buffer_dtypes"][target] = dtypes[key]

        def bind_source(ref):
            if ref == "external:latent" and index:
                return f"step_{index - 1}.next_latent"
            if ref.startswith("external:"):
                return "external:" + name(ref.removeprefix("external:"))
            return name(ref)

        for template in source:
            if index and template["id"] in once:
                continue
            op = deepcopy(template)
            op["id"] = name(op["id"])
            slots = op["graph_slots"]
            slots["inputs"] = {port: bind_source(ref) for port, ref in slots["inputs"].items()}
            slots["outputs"] = {port: name(ref) for port, ref in slots["outputs"].items()}
            ops.append(op)

    exports = graph["execution_exports"]
    for port, spec in exports["ports"].items():
        if port == "next_latent":
            spec["buffer"] = f"step_{steps - 1}." + spec["buffer"]
        elif port.startswith("register_"):
            # The first step produces the register state for the observation.
            spec["buffer"] = "step_0." + spec["buffer"]
    exports["entries"] = {"schedule": entry}
    exports["properties"]["steps"] = steps
    return graph, config, weights


def build_two_observation_circuit(steps, actions, *, register_rows, source_rows, **geometry):
    """Connect two generated schedules through the first observation's pre-RoPE K/V."""
    if type(register_rows) is not int or not 1 <= register_rows <= 64:
        raise ValueError("invalid persistent register capacity")
    first, config, weights = build_circuit(
        steps, actions, register_rows=register_rows, prior_rows=0, source_rows=source_rows, **geometry,
    )
    second, second_config, second_weights = build_circuit(
        steps, actions, register_rows=register_rows, prior_rows=register_rows, source_rows=source_rows, **geometry,
    )
    if weights != second_weights:
        raise ValueError("observation schedules disagree on shared weights")
    config["context_length"] = max(config["context_length"], second_config["context_length"])
    graph = deepcopy(first)
    graph["name"] = "reki_two_observations"
    entry = graph["native_entry"]["function"] = "ck_reki_two_observations"
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    graph["activation_buffers"] = {}
    graph["activation_bindings"] = {}
    first_dtypes = config["activation_buffer_dtypes"]
    config["activation_buffer_dtypes"] = {}
    graph["execution_exports"]["ports"] = {}
    graph["execution_exports"]["entries"] = {"episode": entry}
    graph["execution_exports"]["properties"]["observations"] = 2
    wire = {}

    def buffer(name, spec, dtype):
        graph["activation_buffers"][name] = spec
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    for index, part in enumerate((first, second)):
        prefix = f"frame_{index}."
        dtypes = first_dtypes if index == 0 else second_config["activation_buffer_dtypes"]
        for name, spec in part["activation_buffers"].items():
            if index == 1 and name in wire:
                if spec != graph["activation_buffers"][wire[name]]:
                    raise ValueError(f"register cache edge geometry disagrees: {name}")
                continue
            buffer(prefix + name, spec, dtypes[name])

        def bind(ref):
            if ref.startswith("external:"):
                base = ref.removeprefix("external:")
                if index == 1 and base in wire:
                    return wire[base]
                return "external:" + prefix + base
            return prefix + ref

        for template in part["block_types"]["block"]["body"]["ops"]:
            op = deepcopy(template)
            slots = op["graph_slots"]
            op["id"] = prefix + op["id"]
            slots["inputs"] = {port: bind(ref) for port, ref in slots["inputs"].items()}
            slots["outputs"] = {port: prefix + ref for port, ref in slots["outputs"].items()}
            ops.append(op)
        for label, spec in part["execution_exports"]["ports"].items():
            graph["execution_exports"]["ports"][f"frame_{index}_{label}"] = {
                **spec, "buffer": prefix + spec["buffer"],
            }

        if index == 0:
            width = geometry["width"]
            src_count = (actions + register_rows) * width
            count = register_rows * width
            for layer in range(geometry["layers"]):
                for role, suffix in (("key", "k"), ("value", "v")):
                    spec = first["execution_exports"]["ports"][f"register_{role}_{layer}"]
                    name = f"layers.{layer}.self_attn.prior_{suffix}"
                    target = "frame_0.exported." + name
                    wire[name] = target
                    buffer(target, {"shape": [register_rows, width]}, "bf16")
                    ops.append({
                        "id": target, "op": "slice_bf16_checked", "kernel": "slice_bf16_checked",
                        "returns_status": True,
                        "graph_slots": {"inputs": {"input": prefix + spec["buffer"]}, "outputs": {"out": target}},
                        "params": {"N": count, "S": src_count, "call_constants": {
                            "input_elements": src_count, "offset": 0, "elements": count,
                        }},
                    })
    return graph, config, weights
