"""Resolve borrowed position inputs for a generated decoder feature entry."""

from copy import deepcopy


def bind_positioned_rotary(call, contract, registry):
    if not isinstance(contract, dict) or set(contract) != {"kernel_id", "contract_id"}:
        raise ValueError("positioned feature prefill requires an exact provider and capability")
    kernel = next(
        (item for item in registry["kernels"] if item["id"] == contract["kernel_id"]), None
    )
    if kernel is None or kernel.get("op") != "rope":
        raise ValueError("positioned feature RoPE provider is unavailable")
    function = kernel["impl"]["function"]
    capabilities = [
        item for item in kernel.get("numerical_capabilities", [])
        if item.get("contract_id") == contract["contract_id"]
        and item.get("function") == function and item.get("status") == "validated"
        and "prefill" in item.get("phases", [])
    ]
    parameters = kernel.get("call_abi", {}).get("params", [])
    positions = next((arg for arg in parameters if arg["name"] == "positions"), {})
    if (
        len(capabilities) != 1
        or positions.get("source") != "activation:positions"
        or positions.get("cast") != "const int32_t*"
        or not any(
            port["name"] == "positions" and port["dtype"] == "i32"
            and port["shape"] == [4, "T"] and port["layout"] == "row_major"
            for port in kernel["inputs"]
        )
    ):
        raise ValueError("unsupported positioned feature RoPE ABI")
    rotary = [op for op in call["operations"] if op["op"] in {"rope_qk", "rope_q", "rope_k"}]
    if not rotary:
        raise ValueError("positioned feature prefill has no rotary operation")
    position_arg = {
        "name": "positions", "source": "activation:positions",
        "expr": "g_positioned_prefill_positions", "buffer_ref": "positioned_prefill_positions",
    }
    for op in rotary:
        args = {arg["name"]: arg for arg in op["args"]}
        if (
            op["op"] != "rope_qk"
            or (set(args) - {"pos_offset"}) != ({arg["name"] for arg in parameters} - {"positions"})
            or any(
                args[param["name"]]["source"] != param["source"]
                for param in parameters if param["name"] != "positions"
            )
        ):
            raise ValueError("positioned feature RoPE bindings disagree with the decoder")
        bindings = {**args, "positions": position_arg}
        op["positioned_feature_prefill"] = {
            "op": op["op"],
            "function": function,
            "section": op["section"],
            "layer": op["layer"],
            "args": deepcopy([bindings[arg["name"]] for arg in parameters]),
            "call_abi": {
                "owner": "kernel_map", "kernel_id": kernel["id"],
                "source_file": kernel["_source_file"],
            },
            "resolved_contract": capabilities[0],
        }
