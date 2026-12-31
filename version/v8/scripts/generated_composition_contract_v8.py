"""Fail-closed structural checks for generated component boundaries.

A structural PASS is not numerical parity or runtime certification. Hosts may
prepare inputs and call steps, but an internal edge must be produced and consumed
inside the same lowered graph. No model names or application categories occur here.
"""

from copy import deepcopy
from math import prod, isfinite
import hashlib
import json


def audit_generated_composition(ir, boundaries, output, codegen_report):
    """Check explicit producer/consumer boundaries against actual forward IR.

    Each boundary has `tensor`, `producer` and `consumer` operation names.
    Checking only a common library filename would accept a host-stitched pipeline.
    """
    errors = []
    if not isinstance(codegen_report, dict) or codegen_report.get("skipped_ops") != []:
        errors.append("missing or incomplete code generation")
    ops = [op for op in ir.get("ops", []) if op.get("phase") == "forward"]
    by_name = {}
    producers = {}
    dependencies = {}
    for index, op in enumerate(ops):
        name = op.get("op")
        if not isinstance(name, str) or name in by_name:
            errors.append("missing or duplicate operation identity")
        by_name[name] = (index, op)
        refs = op.get("dataflow", {})
        read = {v.get("tensor") for v in refs.get("inputs", {}).values()}
        read |= {v.get("tensor") for v in op.get("weights", {}).values()}
        for value in refs.get("outputs", {}).values():
            tensor = value.get("tensor")
            if not tensor or tensor in producers:
                errors.append("missing or duplicate tensor producer")
            producers[tensor] = name
            dependencies[tensor] = read
    if not boundaries:
        errors.append("no declared component boundaries")
    ancestors = set()
    output_operations = set()
    pending = [output]
    while pending:
        tensor = pending.pop()
        if tensor in ancestors:
            continue
        ancestors.add(tensor)
        if tensor in producers:
            output_operations.add(producers[tensor])
        pending.extend(dependencies.get(tensor, ()))
    if output not in producers:
        errors.append("output is not generated")
    for edge in boundaries:
        if not isinstance(edge, dict) or any(
            not isinstance(edge.get(k), str) or not edge[k].strip()
            for k in ("tensor", "producer", "consumer")
        ):
            errors.append(
                "boundary requires explicit tensor, producer and consumer identities"
            )
            continue
        tensor, producer, consumer = (
            edge.get(k) for k in ("tensor", "producer", "consumer")
        )
        if (
            producers.get(tensor) != producer
            or producer not in by_name
            or consumer not in by_name
        ):
            errors.append("boundary lacks its declared generated producer/consumer")
            continue
        pi, pop = by_name[producer]
        ci, cop = by_name[consumer]
        writes = [
            v for v in pop["dataflow"]["outputs"].values() if v.get("tensor") == tensor
        ]
        reads = [
            v
            for v in cop.get("dataflow", {}).get("inputs", {}).values()
            if v.get("tensor") == tensor
        ]
        metadata = ir.get("tensors", {}).get(tensor, {})
        if pi >= ci or not reads or metadata.get("kind") not in ("activation", "aux"):
            errors.append("boundary is not an ordered internal activation edge")
        if tensor not in ancestors:
            errors.append("boundary is disconnected from final output")
        if consumer not in output_operations:
            errors.append(
                "declared boundary consumer is disconnected from final output"
            )
        shape = metadata.get("shape")
        dtype = metadata.get("dtype")
        numel = metadata.get("numel")
        if (
            not isinstance(shape, list)
            or any(type(d) is not int or d <= 0 for d in shape)
            or not isinstance(dtype, str)
            or not dtype.strip()
            or type(numel) is not int
            or numel <= 0
            or (
                isinstance(shape, list)
                and all(type(d) is int for d in shape)
                and prod(shape) != numel
            )
        ):
            errors.append(
                "boundary requires complete consistent shape/dtype/extent metadata"
            )
        for ref in writes + reads:
            if any(ref.get(k) != metadata.get(k) for k in ("shape", "dtype", "numel")):
                errors.append("boundary shape/dtype/extent differs")
    return dict(
        schema="cke.generated-composition-audit.v1",
        structural="FAIL" if errors else "PASS",
        errors=errors,
        execution="NOT_TESTED",
        numerical_parity="NOT_TESTED",
    )


def component_only_status(mode):
    if mode not in ("inference", "training"):
        raise ValueError("unsupported execution mode")
    return dict(
        schema="cke.generated-composition-status.v1",
        mode=mode,
        structural="NOT_IMPLEMENTED",
        execution="NOT_TESTED",
        end_to_end="NOT_TESTED",
        host_component_handoff=True,
        reason="Separate generated components with host-owned feature handoff; no composed generated entry.",
    )


def require_generated_e2e(
    report, *, ir=None, boundaries=None, output=None, codegen_report=None
):
    """Reject a completion claim without composed execution AND independent proof.

    Callers must retain individual verdicts; component execution cannot substitute
    for this gate. Structural audit alone cannot establish execution or parity.
    """
    status = report.get("generated_composition", {})
    # Status labels alone cannot certify a connected graph. Recompute structure
    # from compiler artifacts supplied by the certification caller.
    training = status.get("mode") == "training"
    structure = ir or {}
    if training and "forward" in structure:
        structure = dict(structure, ops=[dict(op, phase="forward") for op in structure["forward"]])
    audit = audit_generated_composition(
        structure, boundaries or [], output, codegen_report
    )
    if audit["structural"] != "PASS":
        raise ValueError(
            "generated E2E lacks verified composition: " + "; ".join(audit["errors"])
        )
    required = ("structural", "execution", "numerical_parity", "export_reload")
    missing = [k for k in required if status.get(k) != "PASS"]
    if status.get("mode") == "training":
        missing.extend(
            k
            for k in ("gradients", "optimizer", "frozen_parameters")
            if status.get(k) != "PASS"
        )
    if status.get("mode") not in ("inference", "training"):
        missing.append("mode")
    if status.get("host_component_handoff") is not False:
        missing.append("host_component_handoff")
    if missing:
        raise ValueError("generated E2E not certified: " + ", ".join(missing))
    if training:
        require_training_trace(ir, codegen_report, boundaries, output)
    return deepcopy(status)


def training_inventory(ir):
    """Return the ordered FP32 checkpoints owned by the forward and reverse IR."""
    calls = {op["op_id"]: op for op in ir["forward"]}
    edges = {}
    for op in ir["backward"]:
        for ref in op["dataflow"]["inputs"].values():
            if "from_forward_output" in ref:
                owner = calls[op["forward_ref"]]
                tid = owner["dataflow"]["outputs"][ref["from_forward_output"]]["tensor"]
                if edges.setdefault(tid, ref["tensor"]) != ref["tensor"]:
                    raise ValueError(f"ambiguous reverse edge {tid}")
    forward = [ref["tensor"] for op in ir["forward"]
               for ref in op["dataflow"]["outputs"].values() if ref["tensor"] in edges]
    seeds = [op["loss_value_tensor"] for op in ir["backward"] if op.get("role") == "loss_seed"]
    weights = sorted(tid for tid, meta in ir["tensors"].items() if meta["kind"] == "grad_weight")
    order = forward + seeds + [edges[tid] for tid in reversed(forward)] + weights
    if not forward or len(seeds) != 1 or not weights or len(set(order)) != len(order):
        raise ValueError("incomplete or duplicate training checkpoints")
    return order


def training_digest(ir):
    return hashlib.sha256(json.dumps(
        ir, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require_training_trace(ir, summary, boundaries, output):
    """Bind a training completion claim to the same IR, binary and X-Ray inventory."""
    if summary.get("training_ir_sha256") != training_digest(ir):
        raise ValueError("missing or stale generated training IR")
    trace = summary.get("last_training_xray", {})
    retention = trace.get("retention", {})
    if (not summary.get("runtime_contract_sha256")
            or trace.get("runtime_contract_sha256") != summary["runtime_contract_sha256"]
            or trace.get("passed") is not True or trace.get("first_divergence") is not None
            or retention.get("passed") is not True or retention.get("errors") or retention.get("failures")
            or any(retention.get("counts", {}).get(k, 0) <= 0 for k in ("forward", "gradients", "reads"))):
        raise ValueError("missing native training X-Ray or saved operand evidence")
    order = training_inventory(ir)
    rows = trace.get("checkpoints", [])
    gradients = sorted(t for t in order if ir["tensors"][t]["kind"] == "grad_activation")
    if (not gradients or gradients != summary.get("gradient_edges")
            or not {output, *(b["tensor"] for b in boundaries)}.issubset(order)
            or [row["checkpoint_id"] for row in rows] != order):
        raise ValueError("incomplete training boundary checkpoints")
    for tid, row in zip(order, rows):
        if (row.get("passed") is not True or row.get("elements") != ir["tensors"][tid]["numel"]
                or not isfinite(row.get("max_abs", float("inf"))) or row["max_abs"] < 0):
            raise ValueError(f"invalid training checkpoint {tid}")
