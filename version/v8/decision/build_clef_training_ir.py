"""Bounded FP32 decision training authoring from the canonical Clef circuit.

The caller can request gradients for supplied hidden states.
No forward/backward arithmetic or layer schedule is executed in Python.
"""

import numpy as np
from .package_clef_head import build_circuit, effective_weights
from version.v8.scripts.lower_circuit_training_v8 import (
    lower_circuit_training,
    training_registry,
)


def build_training_ir(
    raw,
    hidden,
    *,
    questions,
    options,
    heads,
    feedforward,
    frozen=(),
    differentiate_hidden=False,
):
    if (
        not isinstance(hidden, np.ndarray)
        or hidden.ndim != 2
        or hidden.dtype != np.float32
    ):
        raise ValueError("frozen hidden features must be a rank-two FP32 array")
    if not np.isfinite(hidden).all():
        raise ValueError("frozen hidden features must be finite")
    for name, value in (
        ("questions", questions),
        ("options", options),
        ("heads", heads),
        ("feedforward", feedforward),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(name + " must be a positive integer")
    for name, value in raw.items():
        if not isinstance(value, np.ndarray) or value.dtype != np.float32:
            raise ValueError(
                "FP32 head training requires explicit FP32 weight arrays: " + name
            )
    tokens, channels = hidden.shape
    width = raw["question_projection.weight"].shape[0]
    graph = build_circuit(
        tokens=tokens,
        questions=questions,
        options=options,
        channels=channels,
        width=width,
        vocabulary=len(raw["output_embedding.weight"]),
        heads=heads,
        feedforward=feedforward,
    )
    weights = effective_weights(graph, raw)
    frozen = set(frozen) | {"output_embedding.weight"}
    if frozen - set(weights):
        raise ValueError("unknown frozen parameter")
    loss = dict(
        kernel_id="grouped_cross_entropy_checked_f32",
        inputs=dict(
            logits="act.option_logits",
            counts="input.option_counts",
            targets="input.labels",
        ),
        params=dict(
            call_constants=dict(
                logits_elements=options,
                count_elements=questions,
                target_elements=questions,
                gradient_elements=options,
                loss_elements=1,
                scratch_elements=options + 1,
                groups=questions,
                options=options,
            )
        ),
        scratch=dict(scratch=options + 1),
    )
    integers = {
        "input_ids",
        "question_spans",
        "option_spans",
        "global_span",
        "option_counts",
        "question_type_ids",
    }
    inputs = {
        n: dict(shape=graph["activation_buffers"][n]["shape"], dtype="i32")
        for n in integers
    }
    inputs.update(
        labels=dict(shape=[questions], dtype="i32"),
    )
    inputs["hidden"] = dict(
        shape=list(hidden.shape), dtype="fp32", requires_grad=differentiate_hidden
    )
    bindings = {n: "input." + n for n in inputs}
    ir = lower_circuit_training(
        graph,
        weights,
        inputs=inputs,
        bindings=bindings,
        frozen=frozen,
        config=dict(
            hidden_size=width,
            intermediate_size=feedforward,
            num_heads=heads,
            num_kv_heads=heads,
            head_dim=width // heads,
            vocab_size=len(raw["output_embedding.weight"]),
            train_tokens=tokens,
            train_batch_policy="fixed",
        ),
        loss=loss,
        activation_dtypes={
            n: "i32" for n in ("option_row_indices", "option_question_indices")
        },
    )
    return ir, weights, graph


def attach_clef_head(decoder, head):
    """Replace a terminal LM projection with a fixed-shape decision objective.

    Inputs are v8 decoder IR1 and the IR1 from build_training_ir with
    differentiate_hidden=True. Keep the decoder vocabulary and geometry.
    Compact lexical IDs are a separate binding from decoder token IDs.
    """
    from copy import deepcopy

    ir = deepcopy(decoder)
    ops = ir["ops"]
    tensors = ir["tensors"]
    cfg = ir["config"]
    if not ops or ops[-1]["op"] != "logits" or ir.get("loss") or ir.get("issues"):
        raise ValueError("expected a clean decoder with a terminal logits projection")
    if any("ignored for train IR" in message for message in ir.get("warnings", [])):
        raise ValueError("decoder skipped unsupported training operations")
    projection = ops.pop()
    hidden = projection["dataflow"]["inputs"]["input"]["tensor"]
    meta = tensors[hidden]
    expected = head["tensors"]["input.hidden"]
    if (
        meta["dtype"] != "fp32"
        or meta["kind"] != "activation"
        or not meta.get("requires_grad")
        or expected.get("dtype") != "fp32"
        or not expected.get("requires_grad")
        or meta["shape"] != expected["shape"]
        or cfg["train_tokens"] != head["config"]["train_tokens"]
    ):
        raise ValueError("expected matching differentiable FP32 hidden states")
    for out in projection["dataflow"]["outputs"].values():
        del tensors[out["tensor"]]
    used = {w["tensor"] for op in ops for w in op["weights"].values()}
    for w in projection["weights"].values():
        if w["tensor"] not in used:
            del tensors[w["tensor"]]
    ir["ops"] = [
        o
        for o in ops
        if o["kernel_id"] or o["op"] not in {"bpe_tokenizer", "lm_head", "weight_tying"}
    ]
    for key in (
        "training_integer_inputs",
        "training_integer_constants",
        "training_float_inputs",
        "training_input_gradients",
        "training_native_contexts",
    ):
        if cfg.get(key):
            raise ValueError("decoder already owns external bindings: " + key)
        cfg[key] = deepcopy(head["config"][key])
    if cfg["training_float_inputs"] != ["input.hidden"] or cfg[
        "training_input_gradients"
    ] != ["input.hidden"]:
        raise ValueError("expected a single differentiable hidden input")
    cfg.update(
        training_float_inputs=[],
        training_input_gradients=[],
        train_batch_policy="fixed",
    )
    for tid, spec in head["tensors"].items():
        if tid == "input.hidden":
            continue
        if tid in tensors:
            raise ValueError("decoder and head tensor collision: " + tid)
        tensors[tid] = deepcopy(spec)
    start = max(op["op_id"] for op in ir["ops"]) + 1
    for i, op in enumerate(deepcopy(head["ops"])):
        op["op_id"] = start + i
        for refs in (op["dataflow"]["inputs"], op["save_for_backward"]):
            for ref in refs.values():
                if ref.get("tensor") == "input.hidden":
                    ref.update(tensor=hidden, kind="activation")
        ir["ops"].append(op)
    ir["loss"] = deepcopy(head["loss"])
    ir["stats"].update(
        forward_ops=len(ir["ops"]),
        metadata_ops=0,
        tensors=len(tensors),
        weights=sum(t["kind"] == "weight" for t in tensors.values()),
    )
    return ir


def compile_clef_training(decoder, head):
    """Generate one native training unit. Refuse partial optimizer coverage."""
    import json
    from pathlib import Path
    from version.v8.scripts import (
        codegen_train_runtime_v8 as codegen,
        generate_train_layout_v8 as planner,
        lower_ir2_backward_v8 as backward,
    )

    root = Path(__file__).resolve().parents[1]
    graph = attach_clef_head(decoder, head)
    registry = training_registry()
    lowered = backward.synthesize_ir2_backward(
        graph,
        registry,
        json.loads((root / "training/kernel_bindings.json").read_text()),
        json.loads((root / "scripts/grad_rules_v8.json").read_text()),
        strict=True,
        allow_partial=False,
        checkpoint_policy="none",
    )
    if lowered["unresolved"]:
        raise ValueError("incomplete joint backward graph")
    manifest = {"config": graph["config"]}
    layout = planner.build_layout(lowered, manifest, 64, strict=True)
    source, summary = codegen.generate_c(
        lowered, registry, manifest=manifest, layout=layout
    )
    if summary["skipped_ops"]:
        raise ValueError(
            "incomplete joint training calls: " + str(summary["skipped_ops"])
        )
    trainable = {
        name.removeprefix("weight.")
        for name, meta in graph["tensors"].items()
        if meta["kind"] == "weight" and meta["requires_grad"]
    }
    writers = lowered["gradient_summary"]["grad_weight_writers"]
    missing = sorted(name for name in trainable if not writers.get("grad.weight." + name))
    if missing:
        raise ValueError("missing joint gradient writers: " + str(missing))
    actual = set(summary["parameter_gradient_order"])
    if actual != trainable:
        raise ValueError(
            "joint gradient coverage mismatch: " + str(sorted(actual ^ trainable))
        )
    return source, summary
