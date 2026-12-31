"""Emit a bounded, status-checked C entry point from resolved call IR.

The circuit and canonical kernel maps own the schedule and ABI. This emitter
only validates their resolved calls, carries named valid extents, and stops on
the first checked provider failure.
"""

from __future__ import annotations

import json
from pathlib import Path
import re

from diagnostic_records_v8 import CALLBACK_HEADERS, RECORD_HEADERS
from scalar_result_v8 import valid_scalar_result
from runtime_extent_contract_v8 import (
    RuntimeExtentContractError,
    normalize_runtime_extents,
)


# Replay only borrows read-only, single-level pointers to these packed C types.
PACKED_BLOCK_POINTER = re.compile(r"const block_q(?:[45]_[01]|8_0|[34568]_K) *\*")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class CheckedCallCodegenError(ValueError):
    pass


def _ident(value: str, where: str) -> str:
    if not isinstance(value, str) or not _IDENT.fullmatch(value):
        raise CheckedCallCodegenError(f"{where} must be a C identifier")
    return value


def _kernel_map(root: Path, kernel_id: str, *, replay=False) -> dict:
    _ident(kernel_id, "kernel id")
    path = root / "version" / "v8" / "kernel_maps" / f"{kernel_id}.json"
    if replay and not path.is_file():
        # Legacy filenames can differ from their unique registry IDs. Never
        # trust a caller-supplied path to choose an implementation.
        registry = json.loads((path.parent / "KERNEL_REGISTRY.json").read_text())
        matches = [row["_source_file"] for row in registry["kernels"] if row["id"] == kernel_id]
        if len(matches) == 1 and Path(matches[0]).name == matches[0]:
            path = path.parent / matches[0]
    if not path.is_file():
        raise CheckedCallCodegenError(f"missing canonical map for {kernel_id}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if replay:
        if doc.get("id") != kernel_id:
            raise CheckedCallCodegenError(f"wrong provider identity for {kernel_id}")
        if not doc.get("impl") and doc.get("signature"):
            from scripts.check_kernel_representation import implementation
            doc["impl"] = implementation(doc)
        doc["_source_file"] = path.name
    return doc


def resolve_entry_segments(entry: dict, ops: list) -> list:
    """Resolve the exact generated call ranges for named entry points."""
    function_name = _ident(entry.get("function"), "entry function")
    segment_specs = entry.get("segments")
    if segment_specs is None:
        segments = [(function_name, 0, len(ops))]
    else:
        if not isinstance(segment_specs, list) or len(segment_specs) < 2:
            raise CheckedCallCodegenError("entry segments require at least two ordered functions")
        identifiers = [op.get("template_op_id") for op in ops]
        segments = []
        start = 0
        names = set()
        for segment in segment_specs:
            if not isinstance(segment, dict) or set(segment) != {"function", "last_op"}:
                raise CheckedCallCodegenError("entry segment requires function and last_op")
            name = _ident(segment["function"], "segment function")
            last_op = _ident(segment["last_op"], "segment last_op")
            if name in names or identifiers.count(last_op) != 1:
                raise CheckedCallCodegenError("duplicate segment function or unresolved last_op")
            names.add(name)
            end = identifiers.index(last_op) + 1
            if end <= start:
                raise CheckedCallCodegenError("entry segments must be nonempty and ordered")
            segments.append((name, start, end))
            start = end
        if start != len(ops):
            raise CheckedCallCodegenError("entry segments must cover every resolved call")
        if function_name in names and segments[0][0] != function_name:
            raise CheckedCallCodegenError("declared native entry collides with a later segment")
    return segments


def _verify_numerical_binding(op, kernel, phase, shared, contracts):
    """Check saved call IR against the shared declaration and exact provider."""
    operation = op.get("op") if op.get("op") in shared else kernel["op"]
    requirement = shared.get(operation)
    if not requirement:
        return
    request = requirement["phases"].get(phase)
    resolved = op.get("resolved_contract") or {}
    expected = request and request["contract_id"]
    matching = [cap for cap in kernel.get("numerical_capabilities", [])
                if cap["contract_id"] == expected and phase in cap["phases"]
                and cap["function"] == op["function"]]
    if (not isinstance(resolved, dict) or not expected or expected not in contracts or len(matching) != 1
            or op.get("op") not in requirement["template_ops"]
            or op.get("required_contract") != request
            or kernel["op"] != requirement["op"]
            or kernel.get("operation_interface") != requirement["operation_interface"]
            or resolved.get("operation_interface") != requirement["operation_interface"]
            or resolved.get("kernel_id") != kernel["id"]
            or resolved.get("function") != op["function"]
            or resolved.get("phase") != phase
            or resolved.get("semantics") != contracts[expected]
            or any(resolved.get(key) != expected for key in
                   ("required_contract_id", "resolved_contract_id", "contract_id"))):
        raise CheckedCallCodegenError(f"{kernel['id']} numerical contract missing or inconsistent")
    # A valid kernel ID alone cannot identify the tensor X-ray should inspect.
    # Recheck saved metadata against the DSL and the exact phase capability.
    binding = {
        "operation": operation,
        "checkpoint": requirement["checkpoint"],
        "implementation": matching[0]["implementation"],
        "interface_call_abi": "validated",
        "selector": matching[0].get("selector"),
    }
    for field, value in binding.items():
        if field not in resolved or resolved[field] != value:
            raise CheckedCallCodegenError(
                f"{kernel['id']} numerical contract {field} differs from "
                f"the registered binding for {op.get('op')}.{phase}"
            )


def emit_checked_calls(call_ir: dict, root: Path, *, provider_replay: bool = False) -> str:
    """Return C for call-ready IR with explicit caller-owned entry buffers.

    The input is the generic call-ready operation representation emitted by
    IR Lower 3, plus a small `entry` declaration for the host ABI. No provider
    selection or model-family behavior occurs here.
    """
    phase = call_ir.get("mode", "prefill")
    if phase not in {"init", "prefill", "decode", "backward"} and not (provider_replay and phase == "training"):
        raise CheckedCallCodegenError(f"unsupported checked execution phase: {phase!r}")
    entry = call_ir.get("entry")
    ops = call_ir.get("operations")
    contract = call_ir.get("runtime_extent_contract")
    if not isinstance(entry, dict) or not isinstance(ops, list) or not ops:
        raise CheckedCallCodegenError("entry and nonempty operations are required")
    if not isinstance(contract, dict):
        raise CheckedCallCodegenError("runtime_extent_contract is required")
    function_name = _ident(entry.get("function"), "entry function")
    segments = resolve_entry_segments(entry, ops)
    params = entry.get("params")
    if not isinstance(params, list) or not params:
        raise CheckedCallCodegenError("entry params are required")
    declarations = []
    parameter_types = {}
    for param in params:
        if not isinstance(param, dict):
            raise CheckedCallCodegenError("entry param must be an object")
        name = _ident(param.get("name"), "entry parameter")
        c_type = param.get("c_type")
        if not isinstance(c_type, str) or not (re.fullmatch(
            r"(?:const )?(?:void|float|int32_t|size_t|int8_t|uint8_t|uint16_t|int)\s*\**", c_type
        ) or (provider_replay and (PACKED_BLOCK_POINTER.fullmatch(c_type) or c_type in CALLBACK_HEADERS or c_type in RECORD_HEADERS or c_type in (
            "uint64_t", "const char *", "const int64_t *", "const int16_t *", "CKDataType", "ck_attention_reduction_t", "uint64_t *", "const CKTokenizer*", "const char*",
            "double *", "bool *", "const char **", "float *const *", "const float *const *", "const void *const *")))):
            raise CheckedCallCodegenError(f"invalid C type for {name}")
        declarations.append(f"{c_type} {name}")
        if name in parameter_types:
            raise CheckedCallCodegenError(f"duplicate entry parameter {name}")
        parameter_types[name] = c_type
    try:
        contract = normalize_runtime_extents(contract, [
            {"op_id": op.get("template_op_id"),
             "produces_runtime_lengths": op.get("produces_runtime_lengths", {}),
             "consumes_runtime_lengths": op.get("consumes_runtime_lengths", []),
             "returns_status": op.get("returns_status", False)}
            for op in ops
        ])
    except RuntimeExtentContractError as error:
        raise CheckedCallCodegenError(str(error)) from error
    lengths = contract.get("runtime_lengths", {})
    if not isinstance(lengths, dict):
        raise CheckedCallCodegenError("runtime lengths must be an object")
    length_outputs = entry.get("runtime_length_outputs", {})
    if not isinstance(length_outputs, dict):
        raise CheckedCallCodegenError("runtime_length_outputs must be an object")
    for name, parameter_name in length_outputs.items():
        if name not in lengths or parameter_types.get(parameter_name) != "int32_t *":
            raise CheckedCallCodegenError(f"invalid host output for runtime length {name}")
    lines = [
        "/* Generated from resolved CKE call IR; caller owns all buffers. */",
        '#include <stddef.h>',
        '#include <stdint.h>',
    ]
    arena_spec = entry.get("arena")
    arena_check = []
    if arena_spec is not None:
        if not isinstance(arena_spec, dict):
            raise CheckedCallCodegenError("entry arena must be an object")
        pointer = arena_spec.get("pointer")
        capacity = arena_spec.get("bytes")
        if parameter_types.get(pointer) != "uint8_t *" or parameter_types.get(capacity) != "size_t":
            raise CheckedCallCodegenError("entry arena requires uint8_t pointer and size_t capacity")
        memory = call_ir.get("memory", {})
        arena = memory.get("arena", {}) if isinstance(memory, dict) else {}
        total = arena.get("total_size") if isinstance(arena, dict) else None
        if not isinstance(total, int) or total <= 0:
            raise CheckedCallCodegenError("call IR lacks a positive planned arena size")
        # Offsets are relative to the caller's base. Keep the base aligned to
        # the strongest selected provider requirement, including scratch.
        alignment = arena.get("alignment", 64)
        if not isinstance(alignment, int) or alignment < 1:
            raise CheckedCallCodegenError("arena alignment must be a positive power of two")
        for op in ops:
            kernel = _kernel_map(root, (op.get("call_abi") or {}).get("kernel_id"))
            for port_kind in ("inputs", "outputs", "weights", "scratch"):
                for port in kernel.get(port_kind, []):
                    port_alignment = port.get("alignment", 1)
                    if not isinstance(port_alignment, int) or port_alignment < 1 or port_alignment & (port_alignment - 1):
                        raise CheckedCallCodegenError("provider alignment must be a positive power of two")
                    alignment = max(alignment, port_alignment)
        if not isinstance(alignment, int) or alignment < 1 or alignment & (alignment - 1):
            raise CheckedCallCodegenError("arena alignment must be a positive power of two")
        buffers = memory.get("activations", {}).get("buffers", [])
        if not isinstance(buffers, list):
            raise CheckedCallCodegenError("call IR lacks planned activation buffers")
        weights = memory.get("weights", {}).get("entries", [])
        if not isinstance(weights, list):
            raise CheckedCallCodegenError("call IR lacks planned weight entries")
        seen_defines = set()
        for buffer in [*weights, *buffers]:
            define = _ident(buffer.get("define"), "planned buffer define")
            offset = buffer.get("abs_offset")
            size = buffer.get("size")
            if define in seen_defines or not isinstance(offset, int) or not isinstance(size, int):
                raise CheckedCallCodegenError("invalid or duplicate planned buffer")
            if offset < 0 or size < 0 or offset + size > total:
                raise CheckedCallCodegenError(f"planned buffer {define} exceeds arena")
            lines.append(f"#define {define} {offset}u")
            seen_defines.add(define)
        lines.append("typedef struct CKCheckedArenaModel { uint8_t *bump; } CKCheckedArenaModel;")
        arena_check = [
            f"    if (!{pointer} || {capacity} < {total}u) return -2;",
            f"    if (((uintptr_t){pointer} & {alignment - 1}u) != 0u) return -2;",
            f"    CKCheckedArenaModel model_storage = {{{pointer}}};",
            "    CKCheckedArenaModel *model = &model_storage;",
        ]
    declarations_seen = set()
    map_docs = []
    # Isolated ABI replays are unit tests of a provider, without a circuit.
    shared = {} if provider_replay else json.loads(
        (root / "version/v8/circuits/shared/numerical_operations.json").read_text())
    shared_ids = {req["contract_id"] for rule in shared.values() for req in rule["phases"].values()}
    contracts = None
    for op in ops:
        if not isinstance(op, dict) or op.get("errors"):
            raise CheckedCallCodegenError("call IR has unresolved provider errors")
        if type(op.get("returns_status")) is not bool or (not provider_replay and not op["returns_status"]):
            raise CheckedCallCodegenError("bounded graph requires checked provider status")
        kernel_id = (op.get("call_abi") or {}).get("kernel_id")
        kernel = _kernel_map(root, kernel_id, replay=provider_replay)
        if provider_replay and op["call_abi"].get("source_file") != kernel["_source_file"]:
            raise CheckedCallCodegenError(f"wrong replay map filename for {kernel_id}")
        # Older maps use a dictionary for implementation notes. Only the list
        # representation contains registered arithmetic capabilities.
        capabilities = kernel.get("numerical_capabilities")
        if op.get("op") in shared or kernel["op"] in shared:
            if contracts is None:
                contracts = json.loads((root / "version/v8/contracts/numerical_execution.json").read_text())["contracts"]
            _verify_numerical_binding(op, kernel, phase, shared, contracts)
        elif shared_ids and isinstance(capabilities, list) and any(
                cap["contract_id"] in shared_ids for cap in capabilities):
            raise CheckedCallCodegenError(f"{kernel_id} numerical contract operation missing")
        required_mode = phase if phase in ("backward", "training") else "inference"
        private = kernel.get("impl", {}).get("linkage") == "internal"
        if private:
            if not provider_replay or kernel["impl"].get("replay_phase") != phase:
                raise CheckedCallCodegenError(f"{kernel_id} is private to its implementation")
        elif kernel.get("modes", {}).get(required_mode) is not True:
            raise CheckedCallCodegenError(f"{kernel_id} is not a {required_mode} provider")
        phases = kernel.get("selection", {}).get("phases")
        declared = kernel.get("provides", {}).get("execution.phase")
        if any(allowed is not None and phase not in allowed for allowed in (phases, declared)):
            raise CheckedCallCodegenError(f"{kernel_id} is not certified for {phase}")
        if kernel.get("impl", {}).get("function") != op.get("function"):
            raise CheckedCallCodegenError(f"resolved function differs from {kernel_id} map")
        declaration = kernel.get("impl", {}).get("c_declaration", "")
        expected_type = "void " if provider_replay and op.get("returns_status") is False else "int "
        if "scalar_result" in kernel["call_abi"] or "replay_return" in kernel["impl"]:
            scalar = kernel["call_abi"].get("scalar_result", kernel["impl"].get("replay_return"))
            if "replay_return" in kernel["impl"] and (
                    "scalar_result" in kernel["call_abi"] or scalar not in ("int", "float")
                    or "status_convention" in kernel["impl"]):
                raise CheckedCallCodegenError(f"{kernel_id} invalid provider return contract")
            result_type = "const char **" if scalar == "const char *" else f"{scalar} *"
            if (not provider_replay or op["returns_status"] or len(ops) != 1
                    or ("scalar_result" in kernel["call_abi"] and not valid_scalar_result(kernel))
                    or parameter_types.get("result") != result_type
                    or any(arg.get("expr") == "result" for arg in op.get("args", []))):
                raise CheckedCallCodegenError(f"{kernel_id} requires a typed diagnostic scalar result")
            if scalar == "bool":
                lines.insert(0, "#include <stdbool.h>")
            expected_type = scalar + " "
        attention_status = op["returns_status"] and declaration.startswith("ck_attention_status_t ")
        # Packed block types are declared by the shared quantization ABI.
        if provider_replay:
            for c_type, header in (RECORD_HEADERS | CALLBACK_HEADERS).items():
                directive = f'#include "{header}"'
                if c_type in declaration and directive not in lines:
                    lines.insert(3, directive)
        if provider_replay and "CKTokenizer" in declaration:
            lines.insert(3, 'typedef struct CKTokenizer CKTokenizer;')
        if provider_replay and "CKDataType " in declaration and '#include "ckernel_dtype.h"' not in lines:
            lines.insert(3, '#include "ckernel_dtype.h"')
        if re.search(r"\bblock_q\w+\b", declaration) and '#include "ckernel_quant.h"' not in lines:
            lines.insert(3, '#include "ckernel_quant.h"')
        if attention_status and '#include "ckernel_engine.h"' not in lines:
            lines.insert(3, '#include "ckernel_engine.h"')
        if not declaration.startswith(expected_type) and not attention_status:
            raise CheckedCallCodegenError(f"{kernel_id} declaration disagrees with its status contract")
        if declaration not in declarations_seen:
            lines.append(declaration)
            declarations_seen.add(declaration)
        map_docs.append(kernel)
    provider_functions = {op["function"] for op in ops}
    if function_name in provider_functions:
        raise CheckedCallCodegenError("entry function collides with provider function")
    for name, _, _ in segments:
        if name in provider_functions:
            raise CheckedCallCodegenError("entry function collides with provider function")
    if lengths:
        lines.append("typedef struct CKRuntimeExtents {")
        for name in lengths:
            lines.append(f"    int32_t {_ident(name, 'runtime length')};")
        lines.append("} CKRuntimeExtents;")
    all_produced = set()
    for segment_function, first, end in segments:
        lines.append(f"int {segment_function}({', '.join(declarations)}) {{")
        if lengths and any(op.get("produces_runtime_lengths") or op.get("consumes_runtime_lengths")
                           for op in ops[first:end]):
            lines.append("    CKRuntimeExtents runtime_extents = {0};")
        if any(op.get("returns_status") for op in ops[first:end]):
            lines.append("    int status = 0;")
        lines.extend(arena_check)
        segment_produced = {
            name for op in ops[first:end]
            for name in op.get("produces_runtime_lengths", {})
        }
        for name, parameter_name in length_outputs.items():
            if name in segment_produced:
                lines.append(f"    if (!{parameter_name}) return -1;")
        produced = set()
        for index in range(first, end):
            op, kernel = ops[index], map_docs[index]
            expected = [p["name"] for p in kernel["call_abi"]["params"]]
            expected_sources = [p["source"] for p in kernel["call_abi"]["params"]]
            args = op.get("args")
            if not isinstance(args, list) or [a.get("name") for a in args] != expected:
                raise CheckedCallCodegenError(f"call {index} differs from canonical ABI order")
            if [a.get("source") for a in args] != expected_sources:
                raise CheckedCallCodegenError(f"call {index} differs from canonical ABI sources")
            for name in op.get("consumes_runtime_lengths", []):
                if name not in produced:
                    raise CheckedCallCodegenError(f"call {index} consumes unproduced length {name}")
            arg_exprs = []
            dimension_bindings = {}
            for arg in args:
                expr = arg.get("expr")
                if not isinstance(expr, str) or not expr.strip():
                    raise CheckedCallCodegenError(f"call {index} has unresolved argument")
                source = arg["source"]
                if provider_replay and source.startswith("const:"):
                    literal = source.removeprefix("const:")
                    declared_selector = re.fullmatch(r"CK_ATTN_REDUCTION_[A-Z0-9_]+", literal) and any(
                        reduction.get("selector") == literal and reduction.get("explicit_selector") is True
                        for reduction in kernel.get("supported_reductions", {}).values()
                    )
                    if expr != literal or not (re.fullmatch(r"-?(?:0|[1-9][0-9]*)|NULL", literal) or
                            re.fullmatch(r"-?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)f", literal)
                            or declared_selector):
                        raise CheckedCallCodegenError(f"call {index} changes constant {source}")
                    arg_exprs.append(literal)
                    continue
                if provider_replay and source.startswith("dim:"):
                    if dimension_bindings.setdefault(source, expr) != expr:
                        raise CheckedCallCodegenError(f"call {index} has inconsistent bindings for {source}")
                if provider_replay or source.startswith("entry:"):
                    from native_entry_binding_v8 import resolve_entry_argument
                    canonical = next(p for p in kernel["call_abi"]["params"]
                                     if p["name"] == arg["name"])
                    try:
                        bound = resolve_entry_argument(
                            entry, kernel, canonical, borrowed_name=expr if provider_replay else None)
                    except ValueError as error:
                        raise CheckedCallCodegenError(str(error)) from error
                    if expr != bound:
                        raise CheckedCallCodegenError("entry argument expression changed after lowering")
                arg_exprs.append(expr)
            statement = f"{op['function']}({', '.join(arg_exprs)});"
            if "scalar_result" in kernel["call_abi"] or "replay_return" in kernel["impl"]:
                lines.append("    if (!result) return -1;")
                lines.append(f"    *result = {statement}")
            elif op.get("returns_status"):
                lines.append(f"    status = {statement}")
                if kernel["impl"].get("status_convention") == "one_on_success":
                    lines.append("    if (status != 1) return status ? status : -1;")
                else:
                    lines.append("    if (status != 0) return status;")
            else:
                lines.append(f"    {statement}")
            for name, result in op.get("produces_runtime_lengths", {}).items():
                if name not in lengths or name in produced:
                    raise CheckedCallCodegenError(f"invalid runtime length producer {name}")
                if not any(a.get("source") == f"output:{result}" and
                           a.get("expr") == f"&runtime_extents.{name}" for a in args):
                    raise CheckedCallCodegenError(f"producer {name} is not bound to output {result}")
                capacity = lengths[name]["capacity"]
                lines.append(f"    if (runtime_extents.{name} < 0 || "
                             f"(size_t)runtime_extents.{name} > {capacity}u) return -2;")
                if not lengths[name].get("allow_zero", False):
                    lines.append(f"    if (runtime_extents.{name} == 0) return -1;")
                produced.add(name)
        if produced != segment_produced:
            raise CheckedCallCodegenError("segment has an unvalidated runtime length")
        if all_produced.intersection(produced):
            raise CheckedCallCodegenError("runtime length is produced in multiple segments")
        all_produced.update(produced)
        for name, parameter_name in length_outputs.items():
            if name in produced:
                lines.append(f"    *{parameter_name} = runtime_extents.{name};")
        lines += ["    return 0;", "}", ""]
    if all_produced != set(lengths):
        raise CheckedCallCodegenError("not every declared runtime length is produced")
    if segments[0][0] != function_name:
        names = [param["name"] for param in params]
        lines.append(f"int {function_name}({', '.join(declarations)}) {{")
        lines.append("    int status = 0;")
        for name, _, _ in segments:
            lines.append(f"    status = {name}({', '.join(names)});")
            lines.append("    if (status != 0) return status;")
        lines += ["    return 0;", "}", ""]
    return "\n".join(lines)
