"""Bounded FP32 prefix inference. Repeated block indices tie parameters, not state."""

from pathlib import Path
import math
from version.v8.scripts.run_training_certification_v8 import initialize_f32_tensors
from version.v8.scripts.checked_transformer_authoring_v8 import transformer_stack
from version.v8.scripts.checked_circuit_authoring_v8 import declared_f32_weight_shapes, linear
from version.v8.scripts.compile_checked_bundle_v8 import compile_declared_f32_graph


def declare(blocks, order, *, tokens=7, width=16, heads=4, inner=32, window=3, vocab=23):
    blocks, order = tuple(blocks), tuple(order)
    if any(type(v) is not int or v < 1 for v in (tokens, width, heads, inner, window, vocab)):
        raise ValueError("positive integer sizes required")
    if width % heads or width // heads % 2 or width // heads > 256:
        raise ValueError("invalid head width")
    if not blocks or any(b not in ("gqa", "delta", "window", "full") for b in blocks):
        raise ValueError("unsupported block")
    if any(type(i) is not int or not 0 <= i < len(blocks) for i in order) or set(order) != set(
        range(len(blocks))
    ):
        raise ValueError("invalid execution order")
    if "gqa" in blocks and heads % 2:
        raise ValueError("GQA needs an even head count")
    if "window" in blocks and window >= tokens:
        raise ValueError("window must truncate history")
    t, h, c, d = tokens, heads, width, width // heads
    ops, shapes = [], {"embeddings": [t, c]}
    previous = "external:embeddings"
    for step, index in enumerate(order):
        kind = blocks[index]
        p = f"step{step}_"
        kv = h // 2 if kind == "gqa" else h
        layer, buffers = transformer_stack(
            tokens=t,
            width=c,
            heads=h,
            kv_heads=kv,
            depth=1,
            inner=inner,
            source=previous,
            weight_namespace="model",
            output="final_norm",
            window=window if kind == "window" else t,
        )

        def rename(key):
            return key.replace("layer0_", p, 1) if key.startswith("layer0_") else key

        for op in layer:
            op["id"] = rename(op["id"])
            for ports in op["graph_slots"].values():
                for key, value in ports.items():
                    ports[key] = rename(value)
            for key, value in op.get("weight_refs", {}).items():
                op["weight_refs"][key] = value.replace(".layers.0.", f".layers.{index}.")
        tail = layer.pop()
        for op in layer:
            if kind == "delta" and op["id"] in {
                p + x
                for x in ("q_head", "k_head", "v_head", "rope", "attention", "attention_token")
            }:
                if op["id"] != p + "attention":
                    continue
                for gate in ("g", "beta"):
                    ops.append(
                        linear(
                            p + gate, p + "norm1", p + gate, c, h, t, f"model.layers.{index}.{gate}"
                        )
                    )
                    shapes[p + gate] = [t, h]
                shapes[p + "state"] = [h, d, d]
                op = dict(
                    id=p + "delta",
                    op="deltanet_rows_checked",
                    kernel="deltanet_rows_checked_f32",
                    returns_status=True,
                    graph_slots=dict(
                        inputs={x: p + x for x in ("q", "k", "v", "g", "beta")},
                        outputs=dict(state=p + "state", output=p + "attention_token"),
                    ),
                    params=dict(
                        T=t,
                        C=c,
                        H=h,
                        D=d,
                        call_constants=dict(
                            q_elements=t * c,
                            k_elements=t * c,
                            v_elements=t * c,
                            g_elements=t * h,
                            beta_elements=t * h,
                            state_elements=h * d * d,
                            output_elements=t * c,
                            tokens=t,
                            heads=h,
                            head_dim=d,
                        ),
                    ),
                )
            ops.append(op)
            for value in op["graph_slots"]["outputs"].values():
                if value not in shapes:
                    shapes[value] = buffers[value.replace(p, "layer0_", 1)]
        previous = p + "output"
    ops.extend([tail, linear("logits", "final_norm", "logits", c, vocab, t, "readout")])
    shapes.update(final_norm=[t, c], logits=[t, vocab])
    return dict(
        version=3,
        name="mixed_prefix",
        family="bounded_graph",
        checked_native_entry=True,
        required_numerical_contracts={
            "linear_rows_checked": dict(
                op="linear_rows_checked",
                template_ops=["linear_rows_checked"],
                operation_interface="linear.row_major.checked.fp32.v1",
                phases=dict(prefill=dict(
                    contract_id="linear_rows_checked_f32_scalar_fp64_accumulation",
                    validation="validated",
                    evidence="version/v8/kernel_maps/linear_rows_checked_f32.json",
                )),
                checkpoint=dict(
                    id="mixed_prefix.linear_rows_checked.output",
                    producer="linear_rows_checked",
                    logical_layout="token_major",
                    axis_names=["token", "channel"],
                ),
            )
        },
        contract=dict(
            runtime_invariants=dict(
                inference_only=True,
                tokens=t,
                width=c,
                heads=h,
                inner=inner,
                vocab=vocab,
                blocks=list(blocks),
                order=list(order),
                window=window,
            )
        ),
        native_entry=dict(
            function="ck_mixed_prefix",
            params=[
                dict(c_type="uint8_t *", name="arena"),
                dict(c_type="size_t", name="arena_bytes"),
            ],
            arena=dict(pointer="arena", bytes="arena_bytes"),
        ),
        sequence=["block"],
        block_types=dict(
            block=dict(
                sequence=["header", "body", "footer"],
                header=[],
                body=dict(type="dense", ops=ops),
                footer=[],
            )
        ),
        activation_buffers={k: dict(shape=v) for k, v in shapes.items()},
        activation_bindings={k: k for k in shapes},
    )


def initialize(graph, seed=41):
    shapes = declared_f32_weight_shapes(graph)
    scales = {key for key in shapes if "norm.weight" in key}
    return initialize_f32_tensors(shapes, seed=seed, std=0.1, unit_scales=scales)


def compile_prefix(folder, graph, weights):
    cfg = graph["contract"]["runtime_invariants"]
    # One bounded body contains the unrolled visits. num_layers must not
    # repeat that body again. Validate the actual edges against the recipe.
    expected = declare(
        **{
            key: cfg[key]
            for key in ("blocks", "order", "tokens", "width", "heads", "inner", "window", "vocab")
        }
    )
    if graph != expected:
        raise ValueError("Circuit disagrees with declared execution order or topology")
    shapes = declared_f32_weight_shapes(graph)
    if set(weights) != set(shapes):
        raise ValueError("Missing or extra weight tensors")
    for key, shape in shapes.items():
        w = weights[key]
        if w.dtype != "float32" or list(w.shape) != shape or not all(map(math.isfinite, w.flat)):
            raise ValueError("Invalid weight tensor: " + key)
    t, h, c = cfg["tokens"], cfg["heads"], cfg["width"]
    config = dict(
        model=graph["name"],
        arch=graph["name"],
        num_layers=1,
        embed_dim=c,
        num_heads=h,
        num_kv_heads=h,
        head_dim=c // h,
        intermediate_size=cfg["inner"],
        context_length=t,
        max_seq_len=t,
        vocab_size=cfg["vocab"],
    )
    return compile_declared_f32_graph(
        Path(folder),
        graph,
        weights,
        source_config=config,
        c_standard="gnu11",
        provider_warnings="report",
    )
