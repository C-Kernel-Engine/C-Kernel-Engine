"""Checked inference and generated training circuits for the residual one-token MTP training pilot.

The caller supplies [teacher hidden, anchor embedding] and a hidden skip row.
The output remains in target hidden space so the caller can share the frozen
vocabulary projection. CKE training lowering owns the reverse pass and optimizer.
"""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph


def circuit(rows, width, rank):
    if any(type(x) is not int or not 1 <= x <= 8192 for x in (rows, width, rank)):
        raise ValueError("invalid MTP head geometry")
    g = Graph("trained_mtp_head", rows, 2 * width, 1, rank)
    g.buffers["skip_row"] = {"shape": [rows, width]}
    g.project("down", "external:input", 2 * width, rank, "down")
    count = rows * rank
    g.op(
        "active",
        "gelu",
        "gelu_rows_erf_checked_f32",
        {"input": "down"},
        rank,
        {
            "gelu_input_elements": count,
            "gelu_input_stride": rank,
            "gelu_output_elements": count,
            "gelu_output_stride": rank,
            "gelu_scratch_elements": count,
            "gelu_rows": rows,
            "gelu_channels": rank,
        },
        M=rows,
        C=rank,
        Q=count,
    )
    g.project("up", "active", rank, width, "up")
    g.add("result", "external:skip_row", "up", width)
    return g.finish()


def training_ir(rows, width, rank, weights, table):
    """Lower the checked head and attach the standard frozen LM projection and CE seed."""
    from version.v8.scripts.lower_circuit_training_v8 import lower_circuit_training

    g = circuit(rows, width, rank)
    vocab, dim = table.shape
    if (
        not 2 <= vocab <= 1_000_000
        or max(rows * vocab, vocab * width + sum(w.size for w in weights.values()))
        >= 2**31
    ):
        raise ValueError("invalid training vocabulary or snapshot size")
    if (
        dim != width
        or weights.keys() != g.weights.keys()
        or any(list(weights[k].shape) != shape for k, (shape, _) in g.weights.items())
    ):
        raise ValueError("incompatible training geometry")
    inputs = {
        name: {"shape": g.buffers[name]["shape"], "dtype": "fp32"}
        for name in ("input", "skip_row")
    }
    ir = lower_circuit_training(
        g.circuit,
        {**weights, "projection": table},
        inputs=inputs,
        bindings={k: "input." + k for k in inputs},
        frozen={"projection"},
        config={
            "hidden_size": width,
            "intermediate_size": rank,
            "num_heads": 1,
            "num_kv_heads": 1,
            "head_dim": width,
            "vocab_size": vocab,
            "train_tokens": rows,
            "train_batch_policy": "fixed",
            "frozen_linear_dx": "fp64_wide_v1",
        },
        loss=None,
    )
    tensors = ir["tensors"]
    for name in ("input.token_ids", "input.targets"):
        tensors[name] = {
            "shape": [rows],
            "numel": rows,
            "kind": "input",
            "dtype": "i32",
            "requires_grad": False,
            "persistent": False,
        }
    tensors["act.logits"] = {
        "shape": [rows, vocab],
        "numel": rows * vocab,
        "kind": "activation",
        "dtype": "fp32",
        "requires_grad": True,
        "persistent": False,
    }
    src = dict(tensors["act.result"], tensor="act.result")
    projection = dict(
        tensors["weight.projection"], tensor="weight.projection", name="projection"
    )
    ir["ops"].append(
        {
            "op_id": len(ir["ops"]),
            "op": "logits",
            "kernel_id": "gemm_blocked_serial",
            "phase": "forward",
            "section": "footer",
            "layer": -1,
            "requires_grad": True,
            "grad_rule": "matmul_backward",
            "dataflow": {
                "inputs": {"input": src},
                "outputs": {"y": dict(tensors["act.logits"], tensor="act.logits")},
            },
            "weights": {"W": projection},
            "save_for_backward": {"input": src, "W": projection},
        }
    )
    return ir


def generate_training(directory, rows, width, rank, weights, table):
    import json
    from pathlib import Path

    from version.v8.scripts.codegen_train_runtime_v8 import generate_c
    from version.v8.scripts.generate_train_layout_v8 import build_layout
    from version.v8.scripts.lower_circuit_training_v8 import training_registry
    from version.v8.scripts.lower_ir2_backward_v8 import synthesize_ir2_backward

    base = Path(__file__).resolve().parent
    registry = training_registry()
    ir = training_ir(rows, width, rank, weights, table)
    backward = synthesize_ir2_backward(
        ir,
        registry,
        json.loads((base.parent / "training/kernel_bindings.json").read_text()),
        json.loads((base / "grad_rules_v8.json").read_text()),
        strict=True,
        allow_partial=False,
        checkpoint_policy="none",
    )
    manifest = {"config": backward["config"]}
    layout = build_layout(backward, manifest, 64, strict=True)
    source, report = generate_c(backward, registry, manifest=manifest, layout=layout)
    trainable = sum(w.size for w in weights.values())
    if (
        report["skipped_ops"]
        or set(report["parameter_gradient_order"]) != set(weights)
        or report["optimizer_pairs"] != len(weights)
        or report["parameter_gradient_snapshot_floats"] != trainable
        or report["optimizer_state_snapshot_floats"] != 2 * trainable
        or [item["tensor"] for item in report["float_inputs"]]
        != ["input.input", "input.skip_row"]
    ):
        raise ValueError("incomplete training plan or incorrect parameter ownership")
    for name, obj in [
        ("forward", ir),
        ("training", backward),
        ("layout", layout),
        ("report", report),
    ]:
        (directory / (name + ".json")).write_text(json.dumps(obj, indent=2))
    (directory / "train.c").write_text(source)
    return report
