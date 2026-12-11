"""Bind a circuit's selected-slot entry to the final feature and LM weight."""

import copy


def plan_decision_readout(ir, providers):
    config = ir["config"]
    ops = ir["operations"]
    contract = config.get("decision_entry_contract")
    capacity = config.get("decision_slot_capacity")
    width = config["embed_dim"]
    vocab = config["vocab_size"]
    if not contract or type(capacity) is not int or not 1 <= capacity <= vocab:
        raise RuntimeError("decision entry requires a resolved provider and valid slot capacity")
    if config.get("logits_layout") != "last" or not ops or ops[-1]["op"] != "logits":
        raise RuntimeError("decision entry requires a terminal last-row LM projection")
    lm = ops[-1]
    features = [a for a in lm["args"] if a.get("buffer_ref") and a["source"].startswith("activation:")]
    weights = [a for a in lm["args"] if a.get("weight_ref") and a["source"].startswith("weight:")]
    if len(features) != 1 or len(weights) != 1:
        raise RuntimeError("decision entry requires exactly one LM feature and weight operand")
    feature, weight = features[0], weights[0]
    buffers = {b["name"]: b for b in ir["memory"]["activations"]["buffers"]}
    entries = {w["name"]: w for w in ir["memory"]["weights"]["entries"]}
    storage = entries[weight["weight_ref"]]
    if buffers[feature["buffer_ref"]]["dtype"] != "fp32" or storage["dtype"] != "bf16":
        raise RuntimeError("decision entry requires FP32 features and BF16 LM weights")
    if storage["size"] != vocab * width * 2:
        raise RuntimeError("decision LM weights do not match the vocabulary and feature dimensions")
    bindings = {
        "entry:features": {**feature, "expr": "last"},
        "entry:head": {**weight, "expr": f"(const uint16_t *)({weight['expr']})"},
        "entry:width": {"expr": str(width)},
        "entry:vocab": {"expr": str(vocab)},
        "entry:slots": {"expr": "slots"},
        "entry:count": {"expr": "slot_count"},
        "entry:capacity": {"expr": str(capacity)},
        "entry:logits": {"expr": "logits"},
        "entry:probabilities": {"expr": "probabilities"},
    }
    kernel_id = contract["kernel_id"]
    provider = providers[kernel_id]
    abi = provider["call_abi"]
    if {a["source"] for a in abi["params"]} != set(bindings) or len(abi["params"]) != len(bindings):
        raise RuntimeError("decision entry provider ABI does not match the declared entry")
    args = [{**bindings[a["source"]], "name": a["name"], "source": a["source"]}
            for a in abi["params"]]
    ops.append({
        "idx": len(ops),
        "op": provider["op"],
        "layer": -1,
        "section": "footer",
        "entry_scope": "decision_block",
        "function": contract["function"],
        "args": args,
        "feature_operand": copy.deepcopy(feature),
        "replaces_op_idx": lm["idx"],
        "resolved_contract": copy.deepcopy(contract),
        "call_abi": {
            "version": abi["version"],
            "owner": "kernel_map",
            "kernel_id": kernel_id,
            "source_file": f"{kernel_id}.json",
        },
        "returns_status": True,
    })
