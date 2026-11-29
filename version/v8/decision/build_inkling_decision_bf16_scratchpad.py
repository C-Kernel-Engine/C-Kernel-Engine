"""Append a fixed-pass scratchpad adapter to a generated BF16 backbone."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def append_scratchpad(engine, *, layer, pass_index, slot, inner):
    prefix = f"scratch{slot}."
    physical = f"scratchpad.{layer}."
    pass_weights = physical + f"pass{pass_index}."
    rows, width = engine.rows, engine.width

    def buffer(name, channels=width):
        return engine.buffer(prefix + name, [rows, channels], "bf16")

    def binary(name, left, right, *, op, kernel=None, weight_shape=None):
        out = buffer(name)
        size = rows * width
        node = {"id": out, "op": op, "kernel": kernel or op, "returns_status": True,
                "graph_slots": {"inputs": {"left": left}, "outputs": {"out": out}},
                "params": {"N": size, "call_constants": {"elements": size}}}
        if weight_shape:
            engine.weights[right] = (weight_shape, "BF16")
            node["weight_refs"] = {"right": right}
        else:
            node["graph_slots"]["inputs"]["right"] = right
        engine.ops.append(node)
        return out

    def scale(name, source, weight):
        result = buffer(name)
        engine.weights[weight] = ([width], "BF16")
        engine.ops.append({
            "id": result, "op": "scale_rows_bf16_checked", "kernel": "scale_rows_bf16_checked",
            "returns_status": True, "weight_refs": {"weight": weight},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"out": result}},
            "params": {"N": rows * width, "D": width,
                       "call_constants": {"elements": rows * width, "gain_elements": width}},
        })
        return result

    def project(name, source, inp, out):
        result = buffer(name, out)
        weight = physical + name + ".weight"
        node = projection_graph(rows, inp, out)["block_types"]["block"]["body"]["ops"][0]
        node.update(id=result, weight_refs={"weight": weight},
                    graph_slots={"inputs": {"input": source}, "outputs": {"output": result}})
        engine.weights[weight] = ([out, inp], "BF16")
        engine.ops.append(node)
        return result

    norm = buffer("norm")
    engine.weights[physical + "norm.weight"] = ([width], "BF16")
    engine.ops.append(bf16_row_norm(norm, engine.current, norm, rows, width, 2.0 ** -23,
                                    "rmsnorm_rows_weighted_single_round_bf16_checked", physical + "norm.weight"))
    scaled = scale("scaled", norm, pass_weights + "scale")
    affine = binary("shifted", scaled, pass_weights + "shift", op="add_bf16_checked",
                    kernel="add_weight_bf16_checked", weight_shape=[rows, width])
    gate = project("gate_proj", affine, width, inner)
    up = project("up_proj", affine, width, inner)
    activated = buffer("activated", inner)
    engine.ops.append({
        "id": activated, "op": "swiglu_bf16_checked", "kernel": "swiglu_bf16_checked", "returns_status": True,
        "graph_slots": {"inputs": {"gate": gate, "up": up}, "outputs": {"out": activated}},
        "params": {"N": rows * inner, "call_constants": {"elements": rows * inner}},
    })
    down = project("down_proj", activated, inner, width)
    adapted = scale("adapted", down, pass_weights + "gain")
    engine.current = binary("output", engine.current, adapted, op="add_bf16_checked")
