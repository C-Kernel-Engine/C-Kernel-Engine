"""Read resolved code-generation capabilities without interpreting C symbols."""

from __future__ import annotations

import re
from typing import Any, Dict


def prefill_history_blockers(ops: list[dict]) -> list[dict]:
    """Explain the provider decisions that require tokenwise continuation."""
    blockers = []
    for op in ops:
        if op.get("entry_scope") == "decision_block":
            continue
        scope = op.get("prefill_history_scope")
        if scope not in (None, "prior_cache", "current_chunk"):
            raise RuntimeError(f"unsupported prefill history scope: {scope!r}")
        name = str(op.get("op", ""))
        attention = name in {
            "attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv",
            "qsa_attention", "mla_attention",
        } or (name.startswith("attention") and name != "attention_gate_projection")
        if scope == "current_chunk" or (attention and scope is None):
            blockers.append({"idx": op.get("idx"), "layer": op.get("layer"), "op": name,
                             "function": op.get("function"), "reason": scope or "undeclared"})
    return blockers


def profile_coordinates(op: Dict[str, Any]) -> str:
    """Pass declared call coordinates through to the generated timer."""
    index = op.get("idx", -1)
    section = op.get("section") or "unknown"
    if type(index) is not int or index < -1 or not re.fullmatch(r"[A-Za-z0-9_.-]+", section):
        raise ValueError("invalid profile call coordinates")
    return f'{index}, "{section}"'



def resolved_quantized_linear_emission(op: Dict[str, Any]) -> Dict[str, Any] | None:
    execution = op.get("resolved_execution")
    if not isinstance(execution, dict) or not execution.get("numerical_contract"):
        return None
    implementation = execution.get("implementation")
    if not isinstance(implementation, dict):
        raise RuntimeError("resolved quantized linear operation has no implementation metadata")
    weight = implementation.get("weight_storage")
    activation = implementation.get("activation_storage")
    diagnostics = implementation.get("diagnostic_providers")
    if not all(isinstance(value, dict) for value in (weight, activation, diagnostics)):
        raise RuntimeError(
            "resolved quantized linear operation is missing map-owned storage or diagnostic providers"
        )
    result = {
        "weight_format": str(weight["format"]),
        "weight_block_elements": int(weight["block_elements"]),
        "weight_block_bytes": int(weight["block_bytes"]),
        "activation_format": str(activation["format"]),
        "activation_block_elements": int(activation["block_elements"]),
        "fp32_activation_function": str(diagnostics["fp32_activation"]),
    }
    row_provider = diagnostics.get("row_quantized")
    if row_provider is not None:
        result["row_quantized_function"] = str(row_provider)
    segmented_provider = implementation.get("segmented_row_provider")
    if segmented_provider is not None:
        if not isinstance(segmented_provider, dict):
            raise RuntimeError("segmented-row linear provider metadata must be an object")
        required_segmented = {
            "function",
            "segment_lengths_dtype",
            "boundary_semantics",
            "fallback",
        }
        if set(segmented_provider) not in (
            required_segmented,
            required_segmented | {"singleton_tail_function"},
        ):
            raise RuntimeError(
                "segmented-row linear provider must define exact function, segment "
                "length dtype, boundary semantics, and fallback"
            )
        if segmented_provider["segment_lengths_dtype"] != "i32":
            raise RuntimeError("segmented-row linear provider requires i32 segment lengths")
        result["segmented_row_provider"] = {
            key: str(value) for key, value in segmented_provider.items()
        }
    return result


def is_q4_q6_q8_linear(capability: Dict[str, Any] | None) -> bool:
    return bool(
        capability
        and capability["weight_format"] in {"q4_k", "q6_k"}
        and capability["activation_format"] == "q8_k"
    )


def resolved_activation_quantization_emission(op: Dict[str, Any]) -> Dict[str, Any] | None:
    capability = op.get("resolved_codegen_capability")
    if not isinstance(capability, dict):
        return None
    if capability.get("operator_family") != "activation_quantization":
        return None
    function = str(op.get("function", "") or "")
    if capability.get("function") != function:
        raise RuntimeError(
            "resolved activation quantization capability does not match the call-ready function"
        )
    storage = capability.get("output_storage")
    if not isinstance(storage, dict):
        raise RuntimeError("resolved activation quantization capability has no output storage")
    required = {
        "format",
        "block_elements",
        "block_bytes",
        "block_elements_symbol",
        "c_block_type",
    }
    if set(storage) != required:
        raise RuntimeError(
            "resolved activation quantization storage must define exact format and block ABI"
        )
    result = {
        "format": str(storage["format"]),
        "block_elements": int(storage["block_elements"]),
        "block_bytes": int(storage["block_bytes"]),
        "block_elements_symbol": str(storage["block_elements_symbol"]),
        "c_block_type": str(storage["c_block_type"]),
    }
    rounding_contract = capability.get("rounding_contract")
    if rounding_contract is not None:
        result["rounding_contract"] = str(rounding_contract)
    prefill_batch = capability.get("prefill_batch")
    if prefill_batch is not None:
        if not isinstance(prefill_batch, dict):
            raise RuntimeError("prefill activation quantization capability must be an object")
        required_batch = {
            "function",
            "row_group",
            "tail_function",
            "rounding_contract",
        }
        if set(prefill_batch) != required_batch:
            raise RuntimeError(
                "prefill activation quantization capability must define exact "
                "function, row group, tail function, and rounding contract"
            )
        row_group = int(prefill_batch["row_group"])
        if row_group <= 1:
            raise RuntimeError("prefill activation quantization row_group must exceed one")
        result["prefill_batch"] = {
            "function": str(prefill_batch["function"]),
            "row_group": row_group,
            "tail_function": str(prefill_batch["tail_function"]),
            "rounding_contract": str(prefill_batch["rounding_contract"]),
        }
    return result


def activation_quantized_row_bytes_expr(
    capability: Dict[str, Any], dimension_expr: str
) -> str:
    return (
        f"(size_t)(({dimension_expr}) / {capability['block_elements_symbol']}) * "
        f"sizeof({capability['c_block_type']})"
    )
