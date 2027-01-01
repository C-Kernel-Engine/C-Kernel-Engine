"""Expand resident request declarations into checked graph IR."""


def resident_graph(spec, capacity):
    """Expand reusable block declarations into the standard checked graph IR."""
    if (
        spec["schema"] != "cke.resident_request.v1"
        or type(capacity) is not int
        or not 1 <= capacity <= 2**20
    ):
        raise ValueError("invalid resident request")
    symbols = {"$capacity": capacity}
    for name, rule in spec["symbols"].items():
        if (
            not all(
                type(rule[k]) is int and rule[k] >= 0
                for k in ("base", "stride", "every")
            )
            or not rule["every"]
            or name == "capacity"
        ):
            raise ValueError("invalid size expression")
        symbols["$" + name] = rule["base"] + capacity // rule["every"] * rule["stride"]

    def resolve(x):
        if isinstance(x, dict):
            return {resolve(k): resolve(v) for k, v in x.items()}
        if isinstance(x, list):
            return [resolve(v) for v in x]
        if isinstance(x, str) and "$" in x:
            if x in symbols:
                return symbols[x]
            x = x.replace("$index", str(symbols["$index"]))
            if "$" in x:
                raise ValueError("unbound symbol " + x)
        return x

    graph = resolve(spec["template"])
    config = resolve(spec["config"])
    ops = graph["block_types"]["block"]["body"]["ops"]
    states = graph["state_transitions"] = {}
    buffers = graph["activation_buffers"] = {}
    types = config["activation_buffer_dtypes"] = {}
    weights = {}

    def declare(name, desc):
        shape, dtype = desc
        if (
            name in buffers
            or not shape
            or not all(type(d) is int and d > 0 for d in shape)
        ):
            raise ValueError("invalid buffer " + name)
        buffers[name] = {"shape": shape}
        types[name] = dtype

    def emit(keys):
        for key in keys:
            op = resolve(spec["operators"][key])
            outputs = op.pop("outputs")
            refs = op.pop("weights")
            ports = op["graph_slots"]
            if set(outputs) != set(ports["outputs"].values()) or set(refs) != set(
                op.get("weight_refs", {}).values()
            ):
                raise ValueError("unbound port " + key)
            for past, future in op.pop("states", {}).items():
                if (
                    future not in outputs
                    or "external:" + past not in ports["inputs"].values()
                ):
                    raise ValueError("invalid state transition")
                declare(past, outputs[future])
                states[past] = future
            for name, desc in outputs.items():
                declare(name, desc)
            for name, desc in refs.items():
                if name in weights and weights[name] != tuple(desc):
                    raise ValueError("inconsistent weight " + name)
                weights[name] = tuple(desc)
            ops.append(op)

    for name, desc in spec["inputs"].items():
        declare(name, resolve(desc))
    emit(spec["prefix"])
    symbols["$previous"] = spec["initial"]
    for index, block in enumerate(spec["sequence"]):
        symbols["$index"] = index
        body = spec["blocks"][block]
        emit(body["ops"])
        symbols["$previous"] = resolve(body["output"])
    emit(spec["suffix"])
    graph["activation_bindings"] = {k: k for k in buffers}
    return graph, config, weights
