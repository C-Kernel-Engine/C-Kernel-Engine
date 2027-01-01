"""Bounded checked-circuit adapter for the shared native training backend.

This is operation-level lowering, independent of model names and topology.
Unsupported providers fail closed. Existing gradient rules own derivatives;
direct FP32 projections/additions declare ABI/save bindings in their maps.
Other operation groups retain explicit bounded translation rules.
"""

from copy import deepcopy
from itertools import chain
import math
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


# The training kernels use contiguous geometry and FP32 external edges.
# Accept only the checked source layouts whose entire span can be verified.
def _pointwise_extent(kind, x, out, constants):
    shape = x["shape"]
    if (not shape or any(type(d) is not int or d <= 0 for d in shape)
            or out["shape"] != shape or x["dtype"] != "fp32" or out["dtype"] != "fp32"):
        raise ValueError("expected matching FP32 activation shapes")
    n, width = math.prod(shape), shape[-1]
    rows = n // width
    if kind <= 2:
        expected = dict(input_elements=n, output_elements=n)
        if kind == 1:
            expected.update(rows=rows, width=width)
        else:
            expected.update(n=n)
    else:
        prefix = "tanh_" if kind == 3 else "gelu_"
        expected = dict(input_elements=n, output_elements=n, input_stride=width,
                        output_stride=width, rows=rows)
        if kind == 3:
            expected.update(columns=width)
        else:
            expected.update(channels=width, scratch_elements=n)
        expected = {prefix + key: val for key, val in expected.items()}
    if n > 2147483647 or any(type(constants.get(k)) is not int or constants[k] != v
                             for k, v in expected.items()):
        raise ValueError("training activation requires a complete contiguous span")
    return n


def lower_circuit_training(
    graph, weights, *, inputs, bindings, frozen, config, loss, activation_dtypes=None,
    bf16_saved_activations=(),
):
    """Lower declared buffers/edges and explicit input/parameter ownership to IR1.

    `inputs` describes runtime inputs; `bindings` maps circuit external names to
    those inputs or frozen weights. Neither supplies model arithmetic.
    """
    from version.v8.scripts.map_training_binding_v8 import resolve_training_binding

    provider_maps = {m["id"]: m for m in training_registry()["kernels"]}
    gradient_document = json.loads(
        (ROOT / "version/v8/scripts/grad_rules_v8.json").read_text()
    )
    gradient_rules = gradient_document["rules"]
    pointwise = gradient_document["pointwise_training_rewrites"]
    from version.v8.scripts.native_entry_binding_v8 import resolve_entry_argument

    if isinstance(bf16_saved_activations, str):
        raise ValueError("provide a collection of BF16 activation operation IDs")
    mixed = set(bf16_saved_activations)
    native_contexts = []
    activation_dtypes = activation_dtypes or {}
    frozen = set(frozen)
    if frozen - set(weights):
        raise ValueError("unknown frozen parameter")
    for name, value in weights.items():
        if str(value.dtype) != "float32":
            raise ValueError("circuit adapter requires FP32 weights: " + name)
    for name, spec in inputs.items():
        if spec.get("dtype") not in ("i32", "fp32"):
            raise ValueError("runtime input binding supports i32 or fp32 only: " + name)
        if not spec.get("shape") or any(
            type(d) is not int or d <= 0 for d in spec["shape"]
        ):
            raise ValueError("invalid input extent: " + name)
    tensors = {}
    ops = []
    integer_inputs = []
    float_inputs = []
    input_gradients = []
    integer_constants = {}

    def ref(tid, shape, kind="activation", dtype="fp32", grad=True):
        if tid in tensors:
            return dict(tensors[tid], tensor=tid)
        m = dict(
            shape=list(shape),
            numel=math.prod(shape),
            kind=kind,
            dtype=dtype,
            requires_grad=grad,
            persistent=kind == "weight",
        )
        tensors[tid] = m
        return dict(m, tensor=tid)

    for name, a in weights.items():
        ref("weight." + name, list(a.shape) or [1], "weight", grad=name not in frozen)

    def weight(n):
        return dict(ref("weight." + n, weights[n].shape), name=n)

    for name, spec in inputs.items():
        grad = spec.get("requires_grad", False)
        if type(grad) is not bool or (grad and spec["dtype"] != "fp32"):
            raise ValueError("only FP32 inputs support a boolean gradient request")
        if grad:
            input_gradients.append("input." + name)
        ref("input." + name, spec["shape"], "input", spec["dtype"], grad)
        if spec["dtype"] == "i32":
            integer_inputs.append("input." + name)
        else:
            float_inputs.append("input." + name)
    integer_inputs.sort()

    def act(n):
        n = n.removeprefix("external:")
        if n in bindings:
            target = bindings[n]
            if target.startswith("weight."):
                return weight(target.removeprefix("weight."))
            if target not in tensors:
                raise ValueError("undeclared input binding: " + target)
            return dict(tensors[target], tensor=target)
        dtype = activation_dtypes.get(n, "fp32")
        return ref(
            "act." + n,
            graph["activation_buffers"][n]["shape"],
            dtype=dtype,
            grad=dtype != "i32",
        )

    def emit(
        name,
        kernel,
        inputs,
        output,
        constants,
        rule=None,
        params=None,
        ws=None,
        saved=None,
        scratch=0,
    ):
        outputs = dict(output=output)
        if scratch:
            outputs["scratch"] = ref("aux." + name, [scratch], grad=False)
        o = dict(
            op_id=len(ops),
            op=name,
            kernel_id=kernel,
            phase="forward",
            section="body",
            layer=0,
            requires_grad=rule is not None,
            map_call=True,
            weights=ws or {},
            params=dict(params or {}, call_constants=constants),
            dataflow=dict(inputs=inputs, outputs=outputs),
            save_for_backward=saved if saved is not None else inputs,
        )
        if rule:
            o["grad_rule"] = rule
        ops.append(o)
        return o

    def gather(name, table, ids, out, rows, capacity, cols, as_weight=False):
        const = dict(
            table_elements=capacity * cols,
            id_elements=rows,
            output_elements=rows * cols,
            rows=rows,
            capacity=capacity,
            channels=cols,
            d_output_elements=rows * cols,
            d_table_elements=capacity * cols,
            scratch_elements=capacity * cols,
        )
        provider = "indexed_rows_weight_train_f32" if as_weight else "indexed_rows_train_f32"
        return emit(
            name,
            provider,
            dict(ids=ids) if as_weight else dict(table=table, ids=ids),
            out,
            const,
            gradient_document["training_provider_rules"][provider],
            ws=dict(table=table) if as_weight else {},
            saved=dict(ids=ids),
        )

    from version.v8.dsl_compiler.checked_blocks import ordered_blocks

    available = set(bindings)
    for section, stages in ordered_blocks(graph):
        for item in chain.from_iterable(stages):
            name = item["id"]
            slots = item["graph_slots"]
            for source in slots["inputs"].values():
                key = source.removeprefix("external:")
                # As in act(), external: may cross a component boundary.
                # A prior producer or a declared runtime binding must exist.
                if key not in available:
                    raise ValueError(f"{section}.{name}: read before production {source}")
            for target in slots["outputs"].values():
                if target in available:
                    raise ValueError(f"{section}.{name}: multiple producers for {target}")
                available.add(target)
            kernel = item["kernel"]
            p = deepcopy(item["params"])
            c = p.pop("call_constants", {})
            inputs = {k: act(v) for k, v in item["graph_slots"]["inputs"].items()}
            outnames = item["graph_slots"]["outputs"]
            out = act(next(iter(outnames.values())))
            ws = {k: weight(v) for k, v in item.get("weight_refs", {}).items()}
            if kernel == "expand_group_row_indices_checked_i32":
                o = emit(name, kernel, inputs, out, c)
                o["dataflow"]["outputs"] = {k: act(v) for k, v in outnames.items()}
                continue
            provider = provider_maps.get(kernel, {})
            contract = provider.get("training_contract", {})
            if contract.get("frozen_forward") is not None:
                if (
                    contract["frozen_forward"]
                    != {
                        "inputs": "nondifferentiable",
                        "outputs": "stop_gradient",
                        "parameters": "external_frozen",
                    }
                    or p.pop("stop_gradient", None) is not True
                    or provider.get("modes", {}).get("training") is not True
                    or ws
                    or any(x.get("requires_grad") is not False for x in inputs.values())
                    or set(outnames)
                    != {port["name"] for port in provider.get("outputs", [])}
                    or len(outnames) != 1
                    or out.get("dtype") != "fp32"
                ):
                    raise ValueError(
                        "frozen component requires explicit nondifferentiable boundary"
                    )
                entry = graph.get("native_entry", {})
                abi = {
                    a["name"]: a for a in provider.get("call_abi", {}).get("params", [])
                }
                declared_contexts = contract.get("borrowed_contexts")
                if not isinstance(declared_contexts, list) or not declared_contexts:
                    raise ValueError(
                        "frozen component requires borrowed context declarations"
                    )
                for context in declared_contexts:
                    if not isinstance(context, dict) or set(context) != {
                        "pointer",
                        "bytes",
                    }:
                        raise ValueError("invalid frozen component context pair")
                    names = {}
                    for field, expected in (
                        ("pointer", "constvoid*"),
                        ("bytes", "size_t"),
                    ):
                        argument = abi.get(context[field])
                        if argument is None:
                            raise ValueError("missing native context argument")
                        bound_name = resolve_entry_argument(entry, provider, argument)
                        parameter = next(
                            p for p in entry["params"] if p["name"] == bound_name
                        )
                        if parameter["c_type"].replace(" ", "") != expected:
                            raise ValueError("invalid borrowed native context type")
                        names[field] = bound_name
                    if names not in native_contexts:
                        native_contexts.append(names)
                tensors[out["tensor"]]["requires_grad"] = False
                out["requires_grad"] = False
                operation = emit(name, kernel, inputs, out, c, params=p)
                symbols = provider.get("call_constant_contract", {}).get(
                    "shape_symbols", {}
                )
                for scratch in provider.get("scratch", []):
                    shape = [
                        c.get(symbols.get(dim, "")) if isinstance(dim, str) else dim
                        for dim in scratch.get("shape", [])
                    ]
                    port = scratch.get("name")
                    if (
                        scratch.get("dtype") != "fp32"
                        or not shape
                        or any(type(d) is not int or d <= 0 for d in shape)
                        or math.prod(shape) > 2147483647
                        or not isinstance(port, str)
                        or port in operation["dataflow"]["outputs"]
                    ):
                        raise ValueError("invalid frozen component scratch contract")
                    operation["dataflow"]["outputs"][port] = ref(
                        "aux." + name + "." + port, shape, grad=False
                    )
                continue
            if kernel not in provider_maps:
                raise ValueError("unsupported circuit training provider: " + kernel)
            broadcast = gradient_document["broadcast_training_rewrites"].get(kernel)
            if broadcast:
                # Gather row zero once per output row. Its adjoint reduces the
                # repeated indices into the shared parameter or input gradient.
                is_bf16 = broadcast == "add_bf16_checked"
                left, right = ("input", "bias") if is_bf16 else ("left", "right")
                if (set(inputs) != {left, right} or ws or len(out["shape"]) != 2
                        or set(outnames) != ({"out"} if is_bf16 else {"output"})):
                    raise ValueError("invalid broadcast ports")
                rows, cols = out["shape"]
                bias = inputs[right]
                if (any(type(n) is not int or n <= 0 for n in (rows, cols))
                        or rows*cols > 2147483647 or inputs[left]["shape"] != [rows, cols]
                        or bias["shape"] not in ([1, cols], [cols])
                        or any(t["dtype"] != "fp32" for t in [out, *inputs.values()])):
                    raise ValueError("invalid broadcast geometry")
                if is_bf16 and (p or c != dict(elements=rows*cols, bias_elements=cols)
                                or any(type(n) is not int for n in c.values())):
                    raise ValueError("invalid BF16 broadcast spans")
                constant_id = "const." + name + ".broadcast_rows"
                if constant_id in tensors:
                    raise ValueError("duplicate compiler-owned broadcast constant")
                indices = ref(constant_id, [rows], kind="aux", dtype="i32", grad=False)
                tensors[constant_id]["persistent"] = True
                indices["persistent"] = True
                integer_constants[constant_id] = [0] * rows
                g = ref("act." + name + ".broadcast", [rows, cols])
                gather(name + ".broadcast", bias, indices, g, rows, 1, cols,
                       as_weight=bias.get("kind") == "weight")
                inputs = dict(left=inputs[left], right=g)
                if not is_bf16:
                    emit(name, broadcast, inputs, out,
                         dict(left_elements=rows*cols, right_elements=rows*cols,
                              output_elements=rows*cols, elements=rows*cols),
                         "add_rows_checked_backward")
                    continue
                kernel = broadcast
                c = dict(elements=rows*cols)
            projection = gradient_document["bf16_projection_rewrites"].get(kernel)
            if projection:
                biased = projection == "linear_rows_bf16_train_bias_forward"
                if (p or set(inputs) != {"input"} or set(outnames) != {"output"}
                        or set(ws) != ({"weight", "bias"} if biased else {"weight"})
                        or any(t["dtype"] != "fp32" for t in [*inputs.values(), *ws.values(), out])):
                    raise ValueError("invalid BF16 projection ports")
                rows, width, channels = (c.get(k) for k in ("rows", "input_width", "output_width"))
                if any(type(n) is not int or n <= 0 for n in (rows, width, channels)):
                    raise ValueError("invalid BF16 projection dimensions")
                x, w, y = rows * width, channels * width, rows * channels
                expected = dict(rows=rows, input_width=width, output_width=channels,
                                input_elements=x, weight_elements=w, output_elements=y,
                                staged_elements=y)
                if biased:
                    expected["bias_elements"] = channels
                scratch = 2*y + (channels if biased else 0)
                if (c != expected or any(type(n) is not int for n in c.values())
                        or max(x+w+channels, scratch) > 2147483647
                        or inputs["input"]["shape"] != [rows, width]
                        or ws["weight"]["shape"] != [channels, width]
                        or out["shape"] != [rows, channels]
                        or (biased and ws["bias"]["shape"] != [channels])):
                    raise ValueError("invalid BF16 projection geometry")
                constants = dict(rows=rows, inputs=width, outputs=channels,
                                 input_elements=x, weight_elements=w, output_elements=y,
                                 saved_input_elements=x, saved_weight_elements=w,
                                 d_output_elements=y, d_input_elements=x, d_weight_elements=w,
                                 scratch_elements=scratch,
                                 backward_scratch_elements=x+w+(channels if biased else 0))
                if biased:
                    constants.update(bias_elements=channels, d_bias_elements=channels)
                aux = {}
                for key, shape in (("saved_input", [rows, width]), ("saved_weight", [channels, width]),
                                   ("scratch", [scratch])):
                    tid = f"aux.projection.{name}.{key}"
                    if tid in tensors:
                        raise ValueError("BF16 projection auxiliary collision")
                    aux[key] = ref(tid, shape, "aux", dtype="bf16", grad=False)
                rule = gradient_document["training_provider_rules"][projection]
                op = emit(name, projection, inputs, out, constants, rule, ws=ws,
                          saved={k: aux[k] for k in ("saved_input", "saved_weight")})
                op["dataflow"]["outputs"].update(aux)
                continue
            storage = gradient_document["bf16_training_rewrites"].get(kernel)
            if storage:
                # Reuse the exact BF16 checked forward on FP32 master edges.
                # The typed saved operands are local to this training operation.
                ports = storage["ports"]
                if (set(inputs) != set(ports) or set(outnames) != {"out"} or ws or p
                        or any(t["dtype"] != "fp32" or t["shape"] != out["shape"]
                               for t in [*inputs.values(), out])):
                    raise ValueError("BF16 training requires matching FP32 master edges")
                n = c.get("elements")
                if (type(n) is not int or not 0 < n <= 2147483647 or n != out["numel"]
                        or any(type(d) is not int or d <= 0 for d in out["shape"])):
                    raise ValueError("invalid BF16 training extent")
                names = ["input"] if len(ports) == 1 else ["left", "right"]
                prefix = "unary_bf16_train_" if len(ports) == 1 else "binary_bf16_train_"
                values = {key: inputs[port] for key, port in zip(names, ports, strict=True)}
                aux = {}
                for key in ["saved_" + k for k in names] + ["packed", "stage"]:
                    tid = f"aux.activation.{name}.{key}"
                    if tid in tensors:
                        raise ValueError("saved activation identity collision")
                    aux[key] = ref(tid, [n], "aux", dtype="bf16", grad=False)
                op = emit(name, prefix + "forward", values, out, dict(n=n, kind=storage["kind"]),
                          prefix + "backward", saved={k: v for k, v in aux.items() if k.startswith("saved_")})
                op["dataflow"]["outputs"].update(aux)
                continue
            if kernel in pointwise and (name in mixed or kernel != "gelu_rows_erf_checked_f32"):
                if set(inputs) != {"input"} or set(outnames) != {"output"} or ws or p:
                    raise ValueError("unexpected training activation ports")
                kind = pointwise[kernel]
                n = _pointwise_extent(kind, inputs["input"], out, c)
                prefix = "activation_train_f32_"
                saved = inputs
                if name in mixed:
                    mixed.remove(name)
                    prefix = "activation_train_bf16_"
                    tid = "aux.activation." + name
                    if tid in tensors:
                        raise ValueError("saved activation identity collision")
                    saved = dict(saved_input=ref(tid, [n], "aux", dtype="bf16", grad=False))
                op = emit(name, prefix + "forward", inputs, out, dict(n=n, kind=kind),
                          prefix + "backward", saved=saved)
                if "saved_input" in saved:
                    op["dataflow"]["outputs"].update(saved)
                continue
            binding = resolve_training_binding(
                provider_maps[kernel],
                gradient_rules,
                inputs=inputs,
                weights=ws,
                output=out,
                constants=c,
            )
            if binding is not None:
                if set(outnames) != {
                    port["name"] for port in provider_maps[kernel].get("outputs", [])
                }:
                    raise ValueError("training output ports disagree with provider")
                rule, bound_constants, saved = binding
                op = emit(
                    name, kernel, inputs, out, bound_constants, rule, ws=ws, saved=saved
                )
                op["dataflow"]["outputs"] = {next(iter(outnames)): out}
                continue
            if kernel == "layernorm_rows_checked_param_epsilon_f32":
                rows = c["norm_rows"]
                cols = c["norm_channels"]
                saved = dict(input=inputs["input"], gamma=ws["gamma"])
                saved.update(
                    mean_cache=ref("aux." + name + ".mean", [rows], grad=False),
                    rstd_cache=ref("aux." + name + ".rstd", [rows], grad=False),
                )
                o = emit(
                    name,
                    "layernorm_train_forward_f32",
                    inputs,
                    out,
                    dict(rows=rows, channels=cols),
                    "layernorm_cached_backward",
                    params=dict(epsilon=p["epsilon"]),
                    ws=ws,
                    saved=saved,
                )
                o["dataflow"]["outputs"].update(
                    mean_cache=saved["mean_cache"], rstd_cache=saved["rstd_cache"]
                )
                continue
            if kernel == "audio_text_embedding_token_major_f32":
                gather(
                    name,
                    ws["table"],
                    inputs["ids"],
                    out,
                    c["tokens"],
                    c["vocabulary"],
                    c["channels"],
                    True,
                )
                continue
            if kernel == "indexed_sum_rows_checked_f32":
                rows = out["shape"][0]
                cols = out["shape"][1]
                gathers = []
                for side in ("left", "right"):
                    table = inputs[side]
                    g = ref("act." + name + "." + side, [rows, cols])
                    gather(
                        name + "." + side,
                        table,
                        inputs[side + "_indices"],
                        g,
                        rows,
                        table["shape"][0],
                        cols,
                    )
                    gathers.append(g)
                emit(
                    name,
                    "add_rows_checked_f32",
                    dict(left=gathers[0], right=gathers[1]),
                    out,
                    dict(
                        left_elements=rows * cols,
                        right_elements=rows * cols,
                        output_elements=rows * cols,
                        elements=rows * cols,
                    ),
                    "add_rows_checked_backward",
                )
                continue
            if kernel in ("token_span_mean_checked_f32", "last_valid_row_checked_f32"):
                rows = out["shape"][0]
                cols = c["channels"]
                capacity = c["token_capacity"]
                c.update(
                    span_count=rows,
                    d_output_elements=rows * cols,
                    d_output_stride=cols,
                    d_input_elements=capacity * cols,
                    d_input_stride=cols,
                    scratch_elements=capacity * cols,
                )
                if kernel == "last_valid_row_checked_f32":
                    saved = dict(spans=inputs["span"])
                    c["output_stride"] = cols
                else:
                    saved = dict(spans=inputs["spans"])
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    "token_span_mean_checked_backward",
                    saved=saved,
                )
                continue
            if kernel == "gelu_rows_erf_checked_f32":
                rows = c["gelu_rows"]
                cols = c["gelu_channels"]
                c.update(
                    input_elements=rows * cols,
                    input_stride=cols,
                    d_output_elements=rows * cols,
                    d_output_stride=cols,
                    d_input_elements=rows * cols,
                    d_input_stride=cols,
                    scratch_elements=rows * cols,
                    rows=rows,
                    channels=cols,
                )
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    "gelu_erf_checked_backward",
                    scratch=rows * cols,
                )
                continue
            if kernel == "attention_cross_token_major_checked_f32":
                q, s, h, d = (
                    c["query_tokens"],
                    c["memory_tokens"],
                    c["heads"],
                    c["head_dim"],
                )
                c["backward_scratch_elements"] = q * h * d + 2 * s * h * d + 2 * s
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    "attention_cross_backward",
                    scratch=c["scratch_elements"],
                )
                continue
            if kernel == "grouped_softmax_weighted_rows_checked_f32":
                groups, rows, cols = c["groups"], c["option_rows"], c["channels"]
                # The shared forward/backward scratch bound covers both providers.
                c.update(
                    d_output_elements=groups * cols,
                    d_output_stride=cols,
                    d_options_elements=rows * cols,
                    d_options_stride=cols,
                    d_fields_elements=groups * cols,
                    d_fields_stride=cols,
                )
                c["scratch_elements"] = max(
                    c["scratch_elements"], (rows + 3 * groups) * cols + 2 * rows
                )
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    "grouped_weighted_checked_backward",
                    scratch=c["scratch_elements"],
                )
                continue
            if kernel in (
                "indexed_cosine_rows_checked_f32",
                "indexed_pair_features_checked_f32",
            ):
                if kernel == "indexed_cosine_rows_checked_f32" and item.get(
                    "training", {}
                ).get("vjp") not in ("normalized_dot", "cosine_similarity"):
                    raise ValueError("indexed cosine requires an explicit training VJP")
                groups, rows, cols = c["groups"], c["rows"], c["channels"]
                c.update(
                    d_output_elements=c["output_elements"],
                    d_left_elements=groups * cols,
                    d_right_elements=rows * cols,
                )
                c["scratch_elements"] = max(
                    c["scratch_elements"], (groups + 2 * rows) * cols
                )
                rule = (
                    "indexed_pair_features_checked_backward"
                    if "pair" in kernel
                    else (
                        "indexed_normalized_dot_checked_backward"
                        if item.get("training", {}).get("vjp") == "normalized_dot"
                        else "indexed_cosine_rows_checked_backward"
                    )
                )
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    rule,
                    params=p,
                    scratch=c["scratch_elements"],
                )
                continue
            if kernel.startswith("scalar_"):
                c.update(d_output_elements=1, d_input_elements=1)
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    kernel.removesuffix("_f32") + "_backward",
                    params=p,
                    ws=ws,
                )
                continue
            if kernel == "scale_vector_checked_f32":
                rows = c["rows"]
                c.update(
                    d_output_elements=rows,
                    d_input_elements=rows,
                    d_gain_elements=1,
                    scratch_elements=rows + 1,
                    backward_scratch_elements=rows + 1,
                )
                emit(
                    name,
                    kernel,
                    inputs,
                    out,
                    c,
                    "scale_vector_checked_backward",
                    scratch=rows + 1,
                )
                continue
            raise ValueError("unsupported circuit training provider: " + kernel)
    if mixed:
        raise ValueError(f"unsupported BF16 saved activations: {sorted(mixed)}")
    return dict(
        format="ir1-train-v7",
        version=1,
        num_layers=0,
        config=dict(
            config,
            training_integer_inputs=integer_inputs,
            training_integer_constants=integer_constants,
            training_float_inputs=sorted(float_inputs),
            training_input_gradients=sorted(input_gradients),
            training_native_contexts=native_contexts,
        ),
        ops=ops,
        tensors=tensors,
        loss=deepcopy(loss),
    )


def training_registry():
    return json.loads((ROOT / "version/v8/kernel_maps/KERNEL_REGISTRY.json").read_text())
