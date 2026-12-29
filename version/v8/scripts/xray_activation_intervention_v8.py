"""Insert calibrated activation boundaries in a checked graph before lowering."""
import copy
import math


def intervene(graph, scales, restore=()):
    """Insert checked Q/DQ on selected internal outputs before lowering. Keep consumers unchanged."""
    if set(restore) - scales.keys():
        raise ValueError("unknown restoration site")
    trial = copy.deepcopy(graph)
    operations = []
    seen = set()
    for op in trial.ops:
        operations.append(op)
        site = op["id"]
        if site not in scales:
            continue
        outputs = op["graph_slots"]["outputs"]
        if outputs != {"output": site} or site == "output" or site in seen:
            raise ValueError(f"expected unique internal output at {site}")
        seen.add(site)
        scale, zero = scales[site]
        if not math.isfinite(scale) or scale <= 0 or type(zero) is not int or not 0 <= zero <= 255:
            raise ValueError(f"invalid quantization at {site}")
        if site in restore:
            continue
        raw = site + "_pre_qdq"
        if raw in trial.buffers or site + "_qdq" in trial.buffers:
            raise ValueError(f"duplicate activation at {site}")
        trial.buffers[raw] = copy.deepcopy(trial.buffers[site])
        outputs["output"] = raw
        n = math.prod(trial.buffers[site]["shape"])
        operations.append({
            "id": site + "_qdq", "op": "affine_qdq_u8_checked",
            "kernel": "affine_qdq_u8_f32", "returns_status": True,
            "graph_slots": {"inputs": {"input": raw}, "outputs": {"output": site}},
            "params": {"N": n, "scale": scale, "call_constants": {
                "input_elements": n, "output_elements": n, "elements": n, "zero_point": zero}},
        })
    if seen != scales.keys():
        raise ValueError("unknown quantization site")
    trial.ops[:] = operations
    return trial.finish()
