#!/usr/bin/env python3
"""Derive a dtype/backward inventory from v8 kernel maps; never infer certification."""

from __future__ import annotations

import argparse
import ast
import hashlib
import html
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
MAPS = ROOT / "version/v8/kernel_maps"
AUTHORING = ROOT / "version/v8/ckernel_engine/python_authoring/nn.py"
DEFAULT_OUT = ROOT / "docs/site/_pages/v8-training-capability-ledger.html"
QUANTIZED = re.compile(r"(?:^|[_-])(?:iq[1-4][_-]|q[2-8]k(?:[_-]|$)|q[2-8](?:[_-]|$)|int[248](?:[_-]|$)|nf4(?:[_-]|$)|mxfp4(?:[_-]|$)|nvfp4(?:[_-]|$)|fp8(?:[_-]|$))")


def _family(document: dict[str, Any], path: Path) -> str:
    quant = document.get("quant") if isinstance(document.get("quant"), dict) else {}
    terms = "_".join(str(value).lower() for value in (
        path.stem, document.get("id", ""), document.get("variant", ""),
        quant.get("weight", ""), quant.get("activation", ""), quant.get("output", ""),
    ))
    if QUANTIZED.search(terms) or (path.stem.startswith("affine_") and "u8" in terms):
        return "quantized"
    if "bf16" in terms:
        return "bf16-tagged"
    if "fp32" in terms or "f32" in terms:
        return "fp32-tagged"
    return "unspecified"


def _authoring_modules() -> tuple[str, list[dict[str, str]]]:
    """Inventory public cke.nn classes without inferring compiler support."""
    raw = AUTHORING.read_bytes()
    tree = ast.parse(raw, filename=str(AUTHORING))
    modules = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name.startswith("_") or node.name == "Module":
            continue
        if not any(isinstance(base, ast.Name) and base.id == "Module" for base in node.bases):
            continue
        modules.append({"name": node.name, "source": str(AUTHORING.relative_to(ROOT)),
                        "lowering_evidence": "NOT_ASSESSED_BY_MAP_INVENTORY",
                        "backward_evidence": "NOT_ASSESSED_BY_MAP_INVENTORY"})
    return hashlib.sha256(raw).hexdigest(), modules


def validate_training_references(providers, rules):
    """Check every ready derivative, including conditional input-only paths."""
    by_id = {row["id"]: row for row in providers}
    if len(by_id) != len(providers):
        raise ValueError("duplicate kernel map id")
    for name, rule in rules.items():
        if rule.get("status") != "ready":
            continue
        operations = list(rule["backward_ops"])
        if "frozen_input_only" in rule:
            operations.append(rule["frozen_input_only"]["operation"])
        for op in operations:
            kid = op["kernel_id"]
            if kid not in by_id or not by_id[kid]["declared_backward"]:
                raise ValueError(f"{name} requires backward provider {kid}")
    for row in providers:
        for path in row["test_paths"]:
            if not (ROOT / path).is_file():
                raise ValueError(f"{row['id']} references missing test {path}")


def validate_forward_contracts(providers, doc):
    """A map may bind a derivative directly or use a compiler-managed rule."""
    rules = doc["rules"]
    managed = doc["training_provider_rules"]
    excluded = doc["non_differentiable_providers"]
    unsupported = set(doc["unsupported_training_providers"])
    seen = set()
    for provider in providers:
        kid = provider["id"]
        direct = provider.get("direct_gradient_rule")
        if not provider["declared_training_forward"] and not direct:
            continue
        seen.add(kid)
        if sum((bool(direct), kid in managed, kid in excluded, kid in unsupported)) != 1:
            raise ValueError(f"{kid} requires exactly one training gradient contract")
        if kid in excluded or kid in unsupported:
            continue
        binding = direct or managed[kid]
        names = binding if isinstance(binding, list) else [binding]
        if not names:
            raise ValueError(f"{kid} has an empty gradient contract")
        for name in names:
            rule = rules.get(name, {})
            if rule.get("status") != "ready" or not rule.get("backward_ops"):
                raise ValueError(f"{kid} lacks a ready backward rule: {name}")
    stale = (set(managed) | set(excluded) | unsupported) - seen
    if stale:
        raise ValueError(f"stale training gradient contracts: {sorted(stale)}")
    for op, name in doc["template_op_to_rule"].items():
        if name is not None and not rules.get(name, {}).get("backward_ops"):
            raise ValueError(f"{op} lacks backward operations for {name}")


def shared_adjoints(providers, doc):
    """Reverse explicit compiler bindings, preserving alternatives and reduction steps."""
    maps = {p["id"]: p for p in providers}
    groups = defaultdict(list)
    for source in providers:
        if not (source["declared_inference"] or source["declared_training_forward"]):
            continue
        kid = source["id"]
        target = doc["broadcast_training_rewrites"].get(kid, kid)
        broadcast = target != kid
        target = doc["bf16_projection_rewrites"].get(target, target)
        routes = [(name, "direct" if target == kid else "projection wrapper")
                  for name in maps[target].get("gradient_rules", [])]
        if target in doc["pointwise_training_rewrites"]:
            # The default erf GELU uses its own checked rule.
            if target != "gelu_rows_erf_checked_f32":
                routes = [("activation_train_f32_backward", "FP32 saved input")]
            routes.append(("activation_train_bf16_backward", "optional BF16 saved input"))
        if target in doc["bf16_training_rewrites"]:
            ports = doc["bf16_training_rewrites"][target]["ports"]
            prefix = "unary" if len(ports) == 1 else "binary"
            routes = [(prefix + "_bf16_train_backward", "BF16 operands")]
        if broadcast:
            routes = [(name, "broadcast addition") for name, _ in routes]
            routes += [("indexed_rows_backward", "reduce shared input"),
                       ("indexed_rows_weight_backward", "reduce shared parameter")]
        for name, path in routes:
            rule = doc["rules"].get(name, {})
            if rule.get("status") != "ready" or not rule.get("backward_ops"):
                raise ValueError(f"unresolved gradient route for {kid}: {name}")
            for op in rule["backward_ops"]:
                backward = op["kernel_id"]
                if not maps.get(backward, {}).get("declared_backward"):
                    raise ValueError(f"{kid} references undeclared backward map {backward}")
                inputs, weights = [], []
                for write in op["writes"]:
                    if "target_input" in write:
                        inputs.append(write["target_input"])
                    if "target_weight" in write:
                        weights.append(write["target_weight"] +
                                       ("?" if write.get("optional_target_weight") else ""))
                groups[backward].append(dict(forward=kid, family=source["family"],
                                             inference=source["declared_inference"],
                                             training=source["declared_training_forward"],
                                             rule=name, path=path, inputs=inputs, weights=weights))
    result = []
    for backward, routes in groups.items():
        forward = sorted({r["forward"] for r in routes})
        inference = sorted({r["forward"] for r in routes if r["inference"]})
        result.append(dict(backward=backward, family=maps[backward]["family"],
                           forward=forward, inference=inference, routes=routes))
    return sorted(result, key=lambda g: (-len(g["inference"]), -len(g["forward"]), g["backward"]))


def _group_sources(rows):
    """Count distinct sources per dtype and take the union across mixed paths."""
    grouped = defaultdict(set)
    for dtype, source in rows:
        grouped[dtype].add(source)
        grouped["All"].add(source)
    return grouped


def render_adjoints(ledger):
    lines = ['<h2 id="shared-adjoints">Which forward maps share a backward kernel?</h2>',
             '<p>Count each source once per backward kernel. The same source can use different saved '
             'precisions or need a second kernel for a reduction. Only explicit compiler routes count. '
             'A shared operation name alone gives no evidence of a binding.</p>',
             '<table class="table"><thead><tr><th>Source family</th><th>Eligible training maps</th>'
             '<th>Bound</th><th>Missing</th><th>Excluded</th><th>Bound inference maps</th>'
             '<th>Distinct backward kernels for inference</th></tr></thead><tbody>']
    groups = ledger["shared_adjoints"]
    targets = {k for g in groups for k in g["forward"]}
    training = _group_sources((p["family"], p["id"]) for p in ledger["providers"]
                              if p["declared_training_forward"])
    inference = _group_sources((r["family"], (r["forward"], g["backward"]))
                               for g in groups for r in g["routes"] if r["inference"])
    for family in ("fp32-tagged", "bf16-tagged", "quantized", "unspecified", "All"):
        selected, pairs = training[family], inference[family]
        excluded = selected.intersection(ledger["excluded_ids"])
        eligible = selected - excluded
        bound = eligible.intersection(targets)
        values = (family, len(eligible), len(bound), len(eligible - bound), len(excluded),
                  len({k for k, _ in pairs}), len({k for _, k in pairs}))
        lines.append('<tr>' + ''.join(f'<td>{v}</td>' for v in values) + '</tr>')
    lines += ['</tbody></table>',
              '<p>Expand a kernel for the source maps, rules and gradient destinations. Roles use the '
              'backward rule’s port names. A question mark marks an optional parameter. Frozen parameters '
              'can still pass gradients to inputs. The inventory records bindings only. Verify the selected '
              'geometry and roles with an executed numerical test before claiming training coverage.</p>']
    for group in groups:
        lines.append(f'<details><summary><code>{html.escape(group["backward"])}</code> '
                     f'({group["family"]}) · {len(group["inference"])} inference maps · '
                     f'{len(group["forward"])} distinct forward maps</summary>'
                     '<table class="table"><thead><tr><th>Forward map</th><th>Family</th><th>Modes</th>'
                     '<th>Rule</th><th>Path</th><th>Inputs</th><th>Parameters</th></tr></thead><tbody>')
        for route in group["routes"]:
            modes = ", ".join(m for m in ("inference", "training") if route[m])
            cells = (route["forward"], route["family"], modes, route["rule"], route["path"],
                     ", ".join(route["inputs"]), ", ".join(route["weights"]))
            lines.append('<tr>' + ''.join(f'<td>{html.escape(v or "—")}</td>' for v in cells) + '</tr>')
        lines.append('</tbody></table></details>')
    return lines


def inventory() -> dict[str, Any]:
    providers: list[dict[str, Any]] = []
    source_hash = hashlib.sha256()
    for path in sorted(MAPS.glob("*.json")):
        if path.name in {"KERNEL_REGISTRY.json", "kernel_bindings.json"}:
            continue
        try:
            raw = path.read_bytes()
            document = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(document, dict) or not document.get("id") or not document.get("op"):
            continue
        source_hash.update(path.name.encode() + b"\0" + raw + b"\0")
        modes = document.get("modes") if isinstance(document.get("modes"), dict) else {}
        tests = document.get("tests") if isinstance(document.get("tests"), dict) else {}
        declared_backward = modes.get("backward") is True
        # ISA introspection reports the last dispatch, without executing a VJP.
        named_backward = document["op"] != "provider_capability" and (
            "backward" in path.stem or "backward" in str(document["id"])
        )
        providers.append({
            "id": str(document["id"]), "op": str(document["op"]),
            "map": str(path.relative_to(ROOT)), "family": _family(document, path),
            "quant": document.get("quant", {}),
            "direct_gradient_rule": document.get("training_contract", {}).get("differentiation", {}).get("gradient_rule"),
            "declared_backward": declared_backward,
            "declared_inference": modes.get("inference") is True,
            "backward_named_without_mode": named_backward and not declared_backward,
            "declared_training_forward": modes.get("training") is True and not declared_backward,
            "test_paths": [item for key in ("unit", "parity") for item in tests.get(key, [])
                           if isinstance(item, str) and re.fullmatch(r"[\w./-]+\.(?:py|c|cpp|sh)", item)],
            "registered_tests": bool(tests.get("parity") or tests.get("unit")),
        })
    doc = json.loads((MAPS.parent / "scripts/grad_rules_v8.json").read_text())
    validate_training_references(providers, doc["rules"])
    validate_forward_contracts(providers, doc)
    rewrites = doc["pointwise_training_rewrites"]
    if (any(type(k) is not int for k in rewrites.values())
            or sorted(rewrites.values()) != [1, 2, 3, 4, 5]
            or set(rewrites) - {r["id"] for r in providers}):
        raise ValueError("pointwise training rewrites must bind five distinct native kinds")
    formats = defaultdict(list)
    activation_formats = defaultdict(list)
    for row in providers:
        if row["declared_backward"] and row["family"] == "quantized":
            if row["quant"]["activation"] in ("int4", "int8"):
                activation_formats[row["quant"]["activation"]].append(row["id"])
            else:
                for quant in row["quant"]["weight"].split("|"):
                    formats[quant].append(row["id"])
        # An addition can serve both forward and backward graphs.
        kid = row["id"]
        binding = row["direct_gradient_rule"] or doc["training_provider_rules"].get(kid)
        if binding:
            row["gradient_rules"] = binding if isinstance(binding, list) else [binding]
        elif kid in doc["non_differentiable_providers"]:
            row["gradient_exclusion"] = doc["non_differentiable_providers"][kid]
        elif kid in doc["unsupported_training_providers"]:
            row["gradient_exclusion"] = "unsupported training provider"
    broadcasts = doc["broadcast_training_rewrites"]
    projections = doc["bf16_projection_rewrites"]
    bf16 = {row["id"] for row in providers if row["family"] == "bf16-tagged"}
    if set(projections) - bf16 or set(projections.values()) - set(doc["training_provider_rules"]):
        raise ValueError("invalid BF16 projection rewrite")
    storage = doc["bf16_training_rewrites"]
    if set(storage) - {row["id"] for row in providers if row["family"] == "bf16-tagged"}:
        raise ValueError("unknown BF16 training rewrite")
    if (set(broadcasts) | set(broadcasts.values())) - {row["id"] for row in providers}:
        raise ValueError("invalid broadcast rewrite")
    translated = set(rewrites) | set(storage) | set(projections) | set(broadcasts)
    inference_bindings = {}
    for family in ("fp32-tagged", "bf16-tagged"):
        rows = [row for row in providers if row["family"] == family and row["declared_inference"]]
        paired, unpaired = [], []
        for row in rows:
            group = paired if row.get("gradient_rules") or row["id"] in translated else unpaired
            group.append(row["id"])
        inference_bindings[family] = {"paired": paired, "unpaired": unpaired}
    authoring_hash, authoring_modules = _authoring_modules()
    operations: list[dict[str, Any]] = []
    by_operation: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in providers:
        by_operation[(row["family"], row["op"])].append(row)
    for (family, op), rows in sorted(by_operation.items()):
        operations.append({"family": family, "map_op": op,
                           "provider_ids": [row["id"] for row in rows],
                           "declared_backward_ids": [row["id"] for row in rows if row["declared_backward"]],
                           "registered_test_ids": [row["id"] for row in rows if row["registered_tests"]],
                           "semantic_operation": "NOT_MAPPED_BY_MAP_INVENTORY",
                           "authoring_module": "NOT_MAPPED_BY_MAP_INVENTORY",
                           "generated_training_evidence": "NOT_MEASURED_BY_MAP_INVENTORY"})
    return {"schema": "cke.v8.training_capability_ledger.v1",
            "shared_adjoints": shared_adjoints(providers, doc),
            "excluded_ids": sorted(doc["non_differentiable_providers"]),
            "source_sha256": source_hash.hexdigest(), "provider_count": len(providers),
            "execution_evidence": "NOT_MEASURED_BY_MAP_INVENTORY", "providers": providers,
            "authoring_source_sha256": authoring_hash, "authoring_modules": authoring_modules,
            "inference_bindings": inference_bindings,
            "pointwise_training_rewrites": rewrites,
            "bf16_training_rewrites": storage,
            "broadcast_training_rewrites": broadcasts,
            "bf16_projection_rewrites": projections,
            "operations": operations, "integer_activation_backward": dict(activation_formats),
            "frozen_backward_formats": dict(sorted(formats.items())),
            "quantized_backward_formats": {k: v for k, v in sorted(formats.items()) if k != "bf16"}}


def render_html(ledger: dict[str, Any]) -> str:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ledger["providers"]:
        groups[(row["family"], row["op"])].append(row)
    lines = ["<!-- TITLE: v8 Training Kernel Capability Ledger -->",
             '<h1>v8 training kernel capability ledger</h1>',
             '<p>Generated from <code>version/v8/kernel_maps/*.json</code> by '
             '<code>version/v8/scripts/build_training_capability_ledger_v8.py</code>. '
             f'Source digest: <code>{ledger["source_sha256"]}</code>; provider maps: {ledger["provider_count"]}.</p>',
             '<p>This is a <strong>map inventory, not a training PASS</strong>. A backward declaration means a '
             'backward provider is registered; it does not prove matching geometry, selection by a generated '
             'circuit, or executed PyTorch parity. BF16-tagged includes storage or arithmetic tags. Quantized '
             'forward maps do not imply quantized-base gradients or QLoRA support. Direct executed evidence: '
             '<code>NOT_MEASURED_BY_MAP_INVENTORY</code>.</p>',
             '<p><strong>What gets a gradient?</strong> The raw GEMV and GEMM providers for FP16 and six GGML formats '
             'compute the input gradient <code>dX = dY @ W</code> with frozen weights. FP16 weights use FP32 gradients and appear in the FP32-tagged family. '
             'Raw projection calls leave the output unchanged for nonpositive dimensions or incomplete packed rows. '
             'Embedding gradients accumulate into existing rows. Repeated IDs round after every update for BF16 '
             'destinations and accumulate in FP32 for mixed destinations. The separate '
             '<code>packed_projection_backward</code> provider uses the formats listed below for generated LoRA. '
             'The base stays frozen while the FP32 adapters learn. See '
             '<code>tests/test_v8_provider_gradients.py</code> for direct kernel checks and '
             '<code>tests/test_v8_packed_lora_training.py</code> for generated training checks.</p>',
             '<p>The externally frozen decoder consumes integer IDs and declares a stop-gradient output. '
             'It is excluded from the gradient target. Training a head on the resulting features does not '
             'update decoder parameters.</p>',
             '<p><strong>FP32 expert training.</strong> ReLU², routed ReLU² and SwiGLU experts and the shared '
             'SwiGLU branch use direct gradient rules in fixed batches. Routing coefficients, expert matrices '
             'and hidden inputs receive gradients. Integer expert choices stay fixed. The generated test '
             '<code>test_generated_expert_training</code> includes repeated expert selections and shared input '
             'gradients. Hidden and intermediate widths are capped at 16,384 to bound native stack arrays.</p>',
             '<p><strong>Frozen eight-bit LoRA bases.</strong> Use <code>quant="int8"</code> for signed '
              'bytes with zero point zero or <code>quant="fp8_e4m3fn"</code> for finite E4M3FN bytes. '
              'Provide row-major weights and a positive FP32 <code>tensor_scale</code> multiplier. '
              'Both paths compute input gradients in FP32 and train FP32 adapters. GGML Q8_0 uses '
              'separate block scales. ModelOpt activation rounding and E5M2 are outside this contract.</p>',
             '<p><strong>Authoring, lowering, and execution are separate.</strong> The public '
             '<code>cke.nn</code> module list below comes from its Python source. A class existing there does '
             'not establish that v8 can lower it, select a backward provider, or certify a generated training '
             'run. Exact kernel-map operation names are not automatically equivalent to Python modules.</p>',
             '<table class="table"><thead><tr><th>Dtype family</th><th>Provider maps</th>'
             '<th>Forward or unspecified</th><th>Declared training forward</th><th>Declared backward</th>'
             '<th>Backward-named without mode</th><th>Maps with registered tests</th></tr></thead><tbody>']
    for family in ("fp32-tagged", "bf16-tagged", "quantized", "unspecified"):
        rows = [row for row in ledger["providers"] if row["family"] == family]
        values = (family, len(rows), sum(not r['declared_backward'] for r in rows),
                  sum(r['declared_training_forward'] for r in rows), sum(r['declared_backward'] for r in rows),
                  sum(r['backward_named_without_mode'] for r in rows), sum(r['registered_tests'] for r in rows))
        lines.append('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in values) + '</tr>')
    lines.append('</tbody></table>')
    lines.extend(render_adjoints(ledger))
    lines += ['<h2>Inference maps with explicit training bindings</h2>',
              '<p>This narrower count starts from maps declaring inference. Each map counts once if it '
              'has a direct gradient binding, a managed training rule or a checked pointwise, broadcast or projection rewrite. '
              'Specialized layouts can share a derivative. Cache updates and integer routing may need a '
              'different training graph. The review list includes frozen and stateful operations. Its length does not measure missing derivatives.</p>',
              '<table class="table"><thead><tr><th>Family</th><th>Inference maps</th>'
              '<th>Explicit binding</th><th>For review</th></tr></thead><tbody>']
    for family, bindings in ledger["inference_bindings"].items():
        matched, missing = len(bindings["paired"]), len(bindings["unpaired"])
        lines.append(f'<tr><td>{family}</td><td>{matched + missing}</td>'
                     f'<td>{matched}</td><td>{missing}</td></tr>')
    lines.append('</tbody></table>')
    for family, bindings in ledger["inference_bindings"].items():
        lines.append(f'<details><summary>Review {family} inference maps without explicit bindings</summary><ul>')
        for kid in bindings["unpaired"]:
            lines.append(f'<li><code>{html.escape(kid)}</code></li>')
        lines.append('</ul></details>')
    lines += ['<h2>Generated FP32 and mixed BF16 activation training</h2>',
              '<p>The circuit trainer supports contiguous squared ReLU, SiLU, tanh, tanh GELU and erf GELU. '
              'Pass the operation IDs in <code>bf16_saved_activations</code> to '
              '<code>lower_circuit_training</code> to save rounded BF16 inputs for backward. '
              'The cast uses a straight-through derivative. Outputs, gradients and optimizer state stay FP32. '
              'Use <code>use_bf16_projection</code> separately for supported dense layers.</p>',
              '<p><code>tests/test_v8_circuit_training_lowering.py</code> exercises each family in FP32, '
              'with BF16 saved inputs, and with three mixed projections. In the last case PyTorch starts '
              'each step from the same FP32 weights after checking the preceding update. Small optimizer '
              'differences can otherwise cross a BF16 rounding midpoint. The native trajectory runs freely.</p>',
              '<table class="table"><thead><tr><th>Source provider</th><th>FP32 backward</th>'
              '<th>BF16 saved input backward</th></tr></thead><tbody>']
    for provider, kind in ledger["pointwise_training_rewrites"].items():
        fp32 = "gelu_erf_backward_checked_f32" if kind == 5 else "activation_train_f32_backward"
        lines.append(f'<tr><td>{html.escape(provider)}</td><td>{fp32}</td>'
                     '<td>activation_train_bf16_backward</td></tr>')
    lines += ['</tbody></table>', '<h2>Checked BF16 inference operations in training</h2>',
              '<p>These source maps reuse the native BF16 forward. The training graph widens the result '
              'to FP32, saves BF16 operands and takes the straight-through derivative of rounding. '
              'Binary gradients flow to both operands. Shapes must match without broadcasting.</p><ul>']
    for provider, spec in ledger["bf16_training_rewrites"].items():
        target = "unary" if len(spec["ports"]) == 1 else "binary"
        lines.append(f'<li><code>{html.escape(provider)}</code> uses <code>{target}_bf16_train_backward</code></li>')
    lines += ['</ul>', '<h2>Shared bias reduction</h2>',
              '<p>FP32 and BF16 broadcast additions expand one bias row using compiler-owned indices. '
              'Backward sums the row gradients into the original bias in FP32. The BF16 path rounds '
              'both operands before addition and rounds the result.</p><ul>']
    for provider, target in ledger["broadcast_training_rewrites"].items():
        lines.append(f'<li><code>{html.escape(provider)}</code> uses <code>{html.escape(target)}</code></li>')
    lines += ['</ul>', '<h2>BF16 dense projections with trainable weights</h2>',
              '<p>These training wrappers call the native BF16 inference projection. Inputs, weights, '
              'optional bias and output round to BF16. The input and weight survive in BF16 for backward. '
              'The projection uses its checked forward reduction. The backward pass uses ordered FP32 '
              'reductions for input, weight and bias gradients. Rounding uses a straight-through derivative. '
              'FP32 master weights and AdamW moments remain trainable. A frozen matrix still propagates '
              'input gradients and has no optimizer slot.</p><ul>']
    for provider, target in ledger["bf16_projection_rewrites"].items():
        lines.append(f'<li><code>{html.escape(provider)}</code> uses <code>{html.escape(target)}</code></li>')
    lines += ['</ul>', '<h2>Integer activation backward</h2>',
              '<p>RMSNorm decodes signed unit-scale activations and upstream gradients. It returns a '
              'saturated integer input gradient and an FP32 scale-parameter gradient. INT4 uses the low '
              'nibble first. These providers do not train GGML weights.</p><ul>']
    for quant, names in sorted(ledger["integer_activation_backward"].items()):
        lines.append(f'<li>{html.escape(quant.upper())} via <code>{html.escape(", ".join(names))}</code></li>')
    lines += ['</ul>', '<h2>Which BF16 weights learn?</h2>',
              '<p>For a trainable dense projection, <code>use_bf16_projection</code> rounds both the input '
              'and weight to BF16 and saves those operands. The backward pass uses the saved weight for '
              '<code>dX</code> and saved input for <code>dW</code>. Reductions, parameter gradients, master '
              'weights and AdamW moments stay in FP32. A bias stays in FP32. Saving only a BF16 activation '
              'does not change the weight dtype.</p>',
              '<p>For frozen LoRA, <code>attach_packed_lora</code> accepts row-major BF16 weight bytes '
              'with <code>quant="bf16"</code>. The base has no FP32 master, gradient or optimizer slot. '
              'The two FP32 adapters receive gradients. The generated tests cover adapter-only training '
              'and propagation through the frozen weight into an earlier trainable layer.</p>',
              '<h2>Frozen projection backward by weight format</h2>',
              '<p>For bitsandbytes NF4, pass high-nibble-first bytes and decoded little-endian FP32 '
              'absolute maxima to <code>pack_bnb_nf4</code>. Each 64-weight block uses one scale. '
              'For double quantization, first run <code>dequantize_blockwise(state.absmax, state.state2) '
              '+ state.offset</code> offline. CKE stores the resulting scales with the codes in a private '
              'format. Use <code>quant="nf4"</code>. This FP32 compute path requires complete blocks per row '
              'and uses a different layout from signed INT4 and GGML Q4.</p>',
              '<p>Each provider returns FP32 input gradients. Packed codes and scales stay fixed. '
              'The generated path accepts up to 1 MiB of block data including any tensor multiplier. '
              'MXFP4 uses an E8M0 scale per 32 values. GGML NVFP4 uses four unsigned E4M3 scales '
              'per 64 values and requires an explicit FP32 tensor multiplier. These contracts exclude '
              'ModelOpt rows, routed experts and derivatives through rounding.</p>',
              '<table class="table"><thead><tr><th>Frozen weight format</th><th>Input gradient providers</th></tr></thead><tbody>']
    for quant, names in ledger["frozen_backward_formats"].items():
        lines.append(f'<tr><td>{html.escape(quant.upper())}</td><td>{html.escape(", ".join(names))}</td></tr>')
    lines += ['</tbody></table>', '<h2>Forward maps with declared gradient contracts</h2>',
              '<p>Only explicit training bindings are counted. An inference-only variant needs a '
              'separate compatibility check before reusing a rule. A shared name cannot establish parity.</p>',
              '<table class="table"><thead><tr><th>Family</th><th>Forward map</th><th>Rule or exclusion</th></tr></thead><tbody>']
    for row in ledger["providers"]:
        status = ", ".join(row.get("gradient_rules", [])) or row.get("gradient_exclusion")
        if status:
            values = row["family"], row["id"], status
            lines.append('<tr>' + ''.join(f'<td>{html.escape(v)}</td>' for v in values) + '</tr>')
    lines += ['</tbody></table>', '<h2>Python authoring modules</h2>',
              '<p>Source digest: <code>' + html.escape(ledger["authoring_source_sha256"]) + '</code>. '
              'Compiler and backward linkage: <code>NOT_ASSESSED_BY_MAP_INVENTORY</code>.</p>',
              '<table class="table"><thead><tr><th>Module</th><th>Authoring source</th>'
              '<th>Lowering evidence</th><th>Backward evidence</th></tr></thead><tbody>']
    for row in ledger["authoring_modules"]:
        source = html.escape(row["source"])
        link = f'<a href="https://github.com/C-Kernel-Engine/C-Kernel-Engine/blob/main/{source}">{source}</a>'
        lines.append('<tr><td>' + html.escape(row["name"]) + '</td><td>' + link + '</td><td>' +
                     html.escape(row["lowering_evidence"]) + '</td><td>' +
                     html.escape(row["backward_evidence"]) + '</td></tr>')
    lines += ['</tbody></table>', '<h2>Exact map operation inventory</h2>',
              '<table class="table"><thead><tr><th>Dtype family</th><th>Exact map operation</th><th>Maps</th>'
              '<th>Declared backward providers</th><th>Backward-named without mode</th></tr></thead><tbody>']
    for (family, op), rows in sorted(groups.items()):
        backward = ", ".join(row['id'] for row in rows if row["declared_backward"]) or "—"
        missing_mode = ", ".join(row['id'] for row in rows if row["backward_named_without_mode"]) or "—"
        values = (family, op, len(rows), backward, missing_mode)
        lines.append('<tr>' + ''.join(f'<td>{html.escape(str(value))}</td>' for value in values) + '</tr>')
    lines += ['</tbody></table>',
              f'<details><summary>All {ledger["provider_count"]} provider maps</summary>',
              '<table class="table"><thead><tr><th>Map</th><th>Provider ID</th><th>Operation</th>'
              '<th>Dtype family</th><th>Backward mode</th><th>Registered test</th></tr></thead><tbody>']
    for row in ledger['providers']:
        map_path = html.escape(row['map'])
        map_link = f'<a href="https://github.com/C-Kernel-Engine/C-Kernel-Engine/blob/main/{map_path}">{map_path}</a>'
        values = (row['id'], row['op'], row['family'],
                  'declared' if row['declared_backward'] else 'missing mode' if row['backward_named_without_mode'] else 'not declared',
                  'registered' if row['registered_tests'] else 'not registered')
        lines.append('<tr><td>' + map_link + '</td>' +
                     ''.join(f'<td>{html.escape(str(value))}</td>' for value in values) + '</tr>')
    lines += ['</tbody></table></details>', '<p>Regenerate with '
              '<code>python3 version/v8/scripts/build_training_capability_ledger_v8.py</code>; use '
              '<code>--check</code> to detect a stale snapshot. Exact provider maps retain dtype, layout, '
              'scratch, implementation, and registered-test details.</p>', '']
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    ledger = inventory()
    rendered = render_html(ledger)
    if args.check:
        if args.out.is_file() and args.out.read_text(encoding="utf-8") == rendered:
            return 0
        print(f"Missing or stale training capability ledger: {args.out}", file=sys.stderr)
        print("Regenerate with python3 version/v8/scripts/build_training_capability_ledger_v8.py"
              " (pass --out if checking a custom path).", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} from {ledger['provider_count']} kernel maps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
