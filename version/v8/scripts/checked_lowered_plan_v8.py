"""Check direct physical ports against the checked entry's final call operands."""


def verify_physical_calls(physical, plan, layout, providers):
    buffers = {b["name"]: b for b in layout["memory"]["activations"]["buffers"]}
    weights = {w["name"]: w for w in layout["memory"]["weights"]["entries"]}
    ops = physical["operations"]
    if len(ops) != len(plan["operations"]):
        raise ValueError("checked lowering changed the physical operation count")
    for op, call in zip(ops, plan["operations"]):
        provider = op["kernel"]
        label = f'{call.get("template_op_id", call["idx"])} ({provider})'
        if (op["idx"] != call["idx"] or op.get("template_op_id") != call.get("template_op_id")
                or call["call_abi"]["kernel_id"] != provider
                or call["function"] != providers[provider]["impl"]["function"]):
            raise ValueError(f"{label}: physical operation and lowered provider disagree")
        if op.get("resolved_contract") != call.get("resolved_contract"):
            raise ValueError(f"{label}: lowered numerical contract changed")
        params = providers[provider]["call_abi"]["params"]
        args = call["args"]
        if [a["name"] for a in args] != [p["name"] for p in params]:
            raise ValueError(f"{label}: ABI parameter order differs from provider")
        for param, arg in zip(params, args):
            kind, _, port = param["source"].partition(":")
            if kind == "runtime":
                constants = op.get("params", {}).get("call_constants", {})
                extents = op.get("runtime_extent_contract") or {}
                binding = op.get("runtime_scalar_bindings", {}).get(port)
                expected = None
                if binding or port in extents.get("runtime_lengths", {}):
                    expected = "runtime_extents." + (binding or port)
                elif port in constants:
                    expected = str(constants[port])
                if expected is not None and arg["expr"] != expected:
                    raise ValueError(f"{label}.{port}: expected scalar {expected}, got {arg['expr']}")
            if kind == "const" and arg["expr"] != port:
                raise ValueError(f"{label}.{arg['name']}: expected literal {port}, got {arg['expr']}")
            # Runtime lengths are actual scalar results in the generated entry.
            if kind == "output" and port in op.get("produces_runtime_lengths", {}).values():
                continue
            if kind in ("weight", "weight_f"):
                info = op.get("weights", {}).get(port)
                if not info or info.get("name") not in weights:
                    continue  # Alternate/fallback weight roles have their own lowering rules.
                ref = info["name"]
                define = weights[ref]["define"]
                role = "weight_ref"
            elif kind in ("activation", "output"):
                info = op.get("activations" if kind == "activation" else "outputs", {}).get(port)
                if not info or info.get("buffer") not in buffers:
                    continue  # Only a physical port with a direct named layout binding.
                ref = info["buffer"]
                buffer = buffers[ref]
                delta = int(info["activation_offset"]) - int(buffer["offset"])
                define = buffer["define"]
                if delta:
                    sign = "+" if delta > 0 else "-"
                    define = f"({define} {sign} {abs(delta)})"
                role = "buffer_ref"
            else:
                continue
            cast = param.get("cast") or {"activation": "const float*", "output": "float*",
                                          "weight": "const void*", "weight_f": "float*"}[kind]
            expected = f"({cast})(model->bump + {define})"
            if arg.get(role) != ref or arg["expr"] != expected:
                raise ValueError(f"{label}.{port}: expected {ref} at {expected}, got {arg['expr']}")
