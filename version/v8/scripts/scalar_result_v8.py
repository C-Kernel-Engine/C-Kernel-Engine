"""Shared contract for single-result diagnostic C calls."""

SCALAR_DTYPES = {"float": "fp32", "int": "int32", "size_t": "size_t",
                 "const char *": "cstring", "bool": "bool"}


def valid_scalar_result(kernel):
    """A return value owns output:result and cannot also signal status."""
    scalar = kernel["call_abi"].get("scalar_result")
    impl = kernel.get("impl", {})
    outputs = kernel.get("outputs", [])
    # A scalar-returning update can also mutate a bound tensor in place.
    # A dispatch result may also accompany one directly bound output buffer.
    inputs = {"input:" + port["name"]: port for port in kernel.get("inputs", [])}
    for port in outputs[1:]:
        alias = port.get("alias_of")
        if alias is None and scalar == "int" and port.get("name") not in (None, "result"):
            binding = "output:" + port["name"]
            if (port.get("dtype") == "fp32" and port.get("access") == "write"
                    and sum(arg.get("ports") == [binding] and arg.get("source") == binding
                            and arg.get("cast") == "float *" for arg in kernel["call_abi"]["params"]) == 1):
                continue
            return False
        source = inputs.get(alias)
        if (not source or port.get("name") == "result" or port.get("access") != "write"
                or any(port.get(k) != source.get(k) for k in ("dtype", "shape", "layout"))
                or not any(arg.get("ports") == [alias, "output:" + port["name"]]
                           and arg.get("cast", "").endswith("*")
                           and not arg["cast"].startswith("const ")
                           for arg in kernel["call_abi"]["params"])):
            return False
    return (isinstance(scalar, str) and scalar in SCALAR_DTYPES
            and kernel.get("selection", {}).get("status") == "diagnostic"
            and (scalar not in ("bool", "const char *") or not kernel["call_abi"]["params"])
            and impl.get("function")
            and impl.get("c_declaration", "").startswith(f"{scalar} {impl['function']}(")
            and bool(outputs) and outputs[0].get("name") == "result"
            and outputs[0].get("dtype") == SCALAR_DTYPES[scalar]
            and outputs[0].get("shape") == [1] and outputs[0].get("access") == "write"
            and not outputs[0].get("alias_of")
            and not any("output:result" in arg.get("ports", [])
                        for arg in kernel["call_abi"]["params"]))
