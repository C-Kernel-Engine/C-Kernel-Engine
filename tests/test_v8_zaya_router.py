"""Generated ZAYA routing checks against eager PyTorch."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_zaya_cca_ingress import SHARD_SHA256
from version.v8.scripts.build_zaya_router_v8 import STEM, TOP1, build_router, router_selection
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph
from version.v8.scripts.xray_operation_bundle_v8 import load_bundle, replay_verdict, write_bundle


def comparison(torch, inputs, prior, weights):
    w = lambda key: weights[STEM + key]

    def linear(x, key, bias=True):
        return torch.nn.functional.linear(x, w(key + ".weight"), w(key + ".bias") if bias else None)

    router_state = linear(inputs, "down_proj")
    if prior is not None:
        router_state = router_state + prior * w("router_states_scale")
    normalized = router_state.float()
    normalized = normalized * torch.rsqrt(normalized.square().mean(dim=-1, keepdim=True) + 1e-5)
    normalized = normalized.bfloat16() * w("router_mlp.norm.weight")
    fc1 = linear(normalized, "router_mlp.fc1")
    gelu1 = torch.nn.functional.gelu(fc1)
    fc2 = linear(gelu1, "router_mlp.fc2")
    gelu2 = torch.nn.functional.gelu(fc2)
    logits = linear(gelu2, "router_mlp.out_proj", bias=False)
    return dict(router_state=router_state, normalized=normalized, fc1=fc1, gelu1=gelu1,
                fc2=fc2, gelu2=gelu2, logits=logits)


def reference_selection(torch, logits, bias):
    probabilities = logits.softmax(dim=-1)
    ids = (probabilities.float() + bias).argmax(dim=-1, keepdim=True)
    skipped = ids == logits.shape[-1] - 1
    return ids.masked_fill(skipped, 0), probabilities.gather(1, ids).float().masked_fill(skipped, 0)



def replay_selection(root, torch, connected_logits, oracle_logits, bias, native_ids, native_routes):
    rows, classes = connected_logits.shape
    oracle_ids, oracle_routes = reference_selection(torch, connected_logits, bias)
    packet = write_bundle(
        root / "selection_xray", operation=TOP1, provider=TOP1,
        contract="moe.router.bf16_softmax_bias_top1.checked.v1", runtime=root / "generated.so",
        context={"boundary": "router_logits", "skip_last": True}, tensors={
            "logits": (connected_logits.view(torch.uint16).numpy(), "bf16_bits", ("token", "class")),
            "bias": (bias.numpy(), "fp32", ("class",)),
            "ids": (native_ids.numpy(), "i32", ("token", "slot")),
            "routes": (native_routes.numpy(), "fp32", ("token", "slot")),
            "oracle_ids": (oracle_ids.to(torch.int32).numpy(), "i32", ("token", "slot")),
            "oracle_routes": (oracle_routes.numpy(), "fp32", ("token", "slot")),
        }, embed_runtime=True,
    )
    _, operands = load_bundle(packet)
    graph = projection_graph(rows, classes, classes)
    graph["name"] = "router_selection_replay"
    graph["block_types"]["block"]["body"]["ops"] = [
        router_selection(rows, classes, True, "external:logits", "bias"),
    ]
    graph["activation_buffers"] = {"logits": {"shape": [rows, classes]}, "expert": {"shape": [rows, 1]},
                                   "route": {"shape": [rows, 1]}}
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    config = {"num_layers": 1, "embed_dim": classes, "intermediate_size": classes,
              "num_heads": 1, "num_kv_heads": 1, "head_dim": classes, "context_length": rows,
              "max_seq_len": rows, "activation_buffer_dtypes": {"logits": "bf16", "expert": "i32", "route": "fp32"}}
    directory = root / "selection_replay"
    directory.mkdir()
    run, arena, view, _ = compile_checked_weight_graph(
        directory, graph, {"bias": operands["bias"]}, {"bias": ([classes], "F32")}, source_config=config,
    )
    view("logits", np.uint16)[:] = operands["logits"]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("expert", np.int32), operands["ids"])
    np.testing.assert_array_equal(view("route", np.float32), operands["routes"])

    connected_ids, connected_routes = reference_selection(torch, oracle_logits, bias)
    local_difference = not (np.array_equal(operands["ids"], operands["oracle_ids"]) and
                            np.array_equal(operands["routes"], operands["oracle_routes"]))
    connected_difference = not (torch.equal(native_ids, connected_ids) and
                                torch.equal(native_routes, connected_routes))
    verdict = replay_verdict(local_difference, connected_difference, not torch.equal(connected_logits, oracle_logits))
    print(f"X-Ray router selection on identical logits: {verdict}")
    np.testing.assert_array_equal(operands["ids"], operands["oracle_ids"])
    np.testing.assert_allclose(operands["routes"], operands["oracle_routes"], rtol=0.008, atol=0.001)

    # Equal scores select the first class by contract. A nonfinite row rejects
    # the entire call and preserves the previously emitted routes.
    view("logits", np.uint16)[:] = 0
    assert run(arena, len(arena)) == 0
    saved = view("expert", np.int32).copy()
    best_bias = int(bias.argmax())
    np.testing.assert_array_equal(saved, 0 if best_bias == classes - 1 else best_bias)
    view("logits", np.uint16)[-1, -1] = 0x7F80
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("expert", np.int32), saved)

def run_router(root, torch, inputs, prior, weights, graph, config, schema):
    def bits(value):
        return value.contiguous().view(torch.uint16).numpy()

    payload = {name: bits(tensor) if schema[name][1] == "BF16" else tensor.numpy()
               for name, tensor in weights.items()}
    run, arena, view, _ = compile_checked_weight_graph(root, graph, payload, schema, source_config=config)
    view("input", np.uint16)[:] = bits(inputs)
    if prior is not None:
        view("prior_state", np.uint16)[:] = bits(prior)
    assert run(arena, len(arena)) == 0

    def tensor(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    expected = comparison(torch, inputs, prior, weights)
    first_difference = None
    for name, ref in expected.items():
        actual = tensor(name)
        torch.testing.assert_close(actual, ref, rtol=0.016, atol=0.001, msg=lambda msg: f"{name}: {msg}")
        if first_difference is None and not torch.equal(actual, ref):
            maximum = (actual.float() - ref.float()).abs().max().item()
            first_difference = f"{name} max_abs={maximum:.8g}"
    print(f"First differing router tensor: {first_difference or 'none'}")

    bias = weights[STEM + "balancing_biases"]
    native_ids = torch.from_numpy(view("expert", np.int32).copy())
    native_routes = torch.from_numpy(view("route", np.float32).copy())
    for logits in (tensor("logits"), expected["logits"]):
        ids, routes = reference_selection(torch, logits, bias)
        torch.testing.assert_close(native_ids, ids.to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(native_routes, routes, rtol=0.008, atol=0.001)
    replay_selection(root, torch, tensor("logits"), expected["logits"], bias, native_ids, native_routes)
    results = (native_ids.numpy(), native_routes.numpy())
    expert_output = None
    if "expert_output" in graph["activation_buffers"]:
        gate_up = weights["mlp.experts.gate_up_proj"]
        down = weights["mlp.experts.down_proj"]
        expected_expert = torch.empty_like(inputs)
        for row, (expert_id, weight) in enumerate(zip(native_ids[:, 0], native_routes[:, 0])):
            gate, up = torch.nn.functional.linear(inputs[row], gate_up[expert_id]).chunk(2)
            projected = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down[expert_id])
            expected_expert[row] = projected * weight
        expert_output = tensor("expert_output").float()
        torch.testing.assert_close(expert_output, expected_expert.float(), rtol=0.016, atol=0.001)
    return check_recovery(run, arena, view, bits(inputs), results, expert_output)


def check_recovery(run, arena, view, input_bits, results, expert_output):
    view("input", np.uint16)[0, 0] = 0x7F80
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("expert", np.int32), results[0])
    np.testing.assert_array_equal(view("route", np.float32), results[1])
    view("input", np.uint16)[:] = input_bits
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("expert", np.int32), results[0])
    np.testing.assert_array_equal(view("route", np.float32), results[1])
    return (*results, expert_output)


@pytest.mark.parametrize("use_prior_state", [False, True])
def test_generated_zaya_router(tmp_path, use_prior_state):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(13)

    def random(shape):
        return (torch.randn(shape, generator=generator) * 0.25).bfloat16()

    graph, config, schema = build_router(3, width=11, router_width=7, experts=3, use_prior_state=use_prior_state, expert_inner=5)
    weights = {name: random(shape) for name, (shape, dtype) in schema.items() if dtype == "BF16"}
    x = random((3, 11))
    prior = random((3, 7)) if use_prior_state else None
    logits = comparison(torch, x, prior, weights)["logits"]
    unbiased_id = int(logits[0].argmax())
    corrected_id = (unbiased_id + 1) % 3
    bias = torch.full((4,), -1.0)
    bias[-1 if use_prior_state else corrected_id] = 2.0
    weights[STEM + "balancing_biases"] = bias
    ids, probabilities, output = run_router(tmp_path, torch, x, prior, weights, graph, config, schema)
    if use_prior_state:
        np.testing.assert_array_equal(ids, 0)
        np.testing.assert_array_equal(probabilities, 0)
        np.testing.assert_array_equal(output, 0)
    else:
        assert ids[0, 0] == corrected_id != unbiased_id
        assert 0 < probabilities[0, 0] < 1


def test_released_zaya_router(tmp_path):
    shard = os.environ.get("CK_ZAYA_LAYER0_SHARD")
    fixture = os.environ.get("CK_ZAYA_ROUTER_REFERENCE")
    if not shard or not fixture:
        pytest.skip("released layer-zero shard and publisher router capture are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with Path(shard).open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SHARD_SHA256
    with np.load(fixture, allow_pickle=False) as source:
        x = torch.from_numpy(source["router_input"][0].copy()).bfloat16()
        expected_ids = source["selected_expert"].copy()
        expected_routes = source["selected_probability"].copy()
        expected_output = source["expert_output"].copy()
    graph, config, schema = build_router(x.shape[0], expert_inner=2048)
    with safe_open(shard, framework="pt", device="cpu") as source:
        weights = {name: source.get_tensor("model.layers.0." + name) for name in schema}
    ids, routes, output = run_router(tmp_path, torch, x, None, weights, graph, config, schema)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(routes, expected_routes, atol=0.001, rtol=0.008)
    error = np.abs(output.numpy() - expected_output)
    print(f"Released experts max_abs={error.max():.8g}")
    np.testing.assert_allclose(output, expected_output, atol=0.001, rtol=0.016)
