"""Declare the FP32 router of a routed INTELLECT-3 GGUF block."""

from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph


def build_circuit(rows, *, layer=1):
    if type(rows) is not int or not 1 <= rows <= 4096:
        raise ValueError("invalid INTELLECT-3 router row count")
    if type(layer) is not int or not 1 <= layer < 46:
        raise ValueError("INTELLECT-3 has routed experts only in blocks 1 through 45")
    prefix = f"blk.{layer}"
    return sigmoid_router_graph(
        "intellect3_router", rows, 4096, 128, 8, 1.0,
        f"{prefix}.ffn_gate_inp.weight", f"{prefix}.exp_probs_b.bias",
    )
