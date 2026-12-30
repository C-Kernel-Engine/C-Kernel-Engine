"""Shared contract for single-result diagnostic C calls."""

SCALAR_DTYPES = {"float": "fp32", "int": "int32", "size_t": "size_t",
                 "const char *": "cstring", "bool": "bool"}


def valid_scalar_result(kernel):
    """A return value owns output:result and cannot also signal status."""
    scalar = kernel["call_abi"].get("scalar_result")
    impl = kernel.get("impl", {})
    outputs = kernel.get("outputs", [])
    return (isinstance(scalar, str) and scalar in SCALAR_DTYPES
            and kernel.get("selection", {}).get("status") == "diagnostic"
            and (scalar not in ("bool", "const char *") or not kernel["call_abi"]["params"])
            and impl.get("function")
            and impl.get("c_declaration", "").startswith(f"{scalar} {impl['function']}(")
            and len(outputs) == 1 and outputs[0].get("name") == "result"
            and outputs[0].get("dtype") == SCALAR_DTYPES[scalar]
            and outputs[0].get("shape") == [1] and outputs[0].get("access") == "write"
            and not outputs[0].get("alias_of")
            and not any("output:result" in arg.get("ports", [])
                        for arg in kernel["call_abi"]["params"]))
