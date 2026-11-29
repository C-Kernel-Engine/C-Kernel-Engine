"""Author and compile a diagnostic FP32 Q/K prefill variant of Qwen3.5."""

from copy import deepcopy
import json

from version.v8.scripts import ck_run_v8


def fp32_qk_prefill_manifest(manifest, *, graph_name, recurrent_contract):
    prepared = deepcopy(manifest)
    graph = prepared["template"]
    if graph.get("name") != "qwen35":
        raise ValueError("expected the Qwen3.5 backbone template")
    graph["name"] = graph_name

    contracts = graph["required_numerical_contracts"]
    bf16_norm = contracts["decoder.recurrent_qk_l2_norm_bf16_pytorch"]
    fp32_norm = deepcopy(bf16_norm)
    del bf16_norm["phases"]["prefill"]
    fp32_norm["operation_interface"] = "recurrent_qk_l2_norm.fp32_inplace.v1"
    fp32_norm["phases"] = {
        "prefill": {
            "contract_id": "recurrent_qk_l2_pytorch_fp32_reduce_fp32_output",
            "validation": "validated",
            "evidence": "Compute Q/K normalization in FP32 before the recurrence.",
        },
    }
    contracts["decoder.recurrent_qk_l2_norm_fp32_prefill"] = fp32_norm
    contracts["decoder.recurrent_core_bf16_pytorch"]["phases"]["prefill"] = {
        "contract_id": recurrent_contract,
        "validation": "observed",
        "evidence": "Use the declared FP32 Q/K recurrence prefill boundary.",
    }

    for block in graph["block_types"].values():
        for op in block.get("body", {}).get("ops_by_kind", {}).get("recurrent", []):
            if isinstance(op, dict) and op.get("op") == "recurrent_core":
                slots = op.get("graph_slots_by_phase", {}).get("prefill")
                if slots:
                    del slots["inputs"]["packed_qkv"]
    return prepared

def compile_prefill_manifest(prepared, output, context):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "weights_manifest.json"
    destination.write_text(json.dumps(prepared) + "\n")
    ir = ck_run_v8.step_build_ir(destination, output, context_len=context,
                                 logits_layout="last", refresh_circuit=False)
    source = ck_run_v8.step_codegen(output, ir)
    return ck_run_v8.step_compile(source, output)
