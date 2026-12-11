"""Compare a connected generated LingBot-VLA 2.0 layer against CPU PyTorch."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_lingbot_action_layer_v8 import build_circuit, build_stack
from version.v8.scripts.build_lingbot_routed_mlp_v8 import EXPERT
from version.v8.scripts.build_lingbot_velocity_v8 import (
    FREQUENCY_WEIGHT, build_circuit as velocity_circuit,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

# lerobot/lingbot_vla_v2_robotwin @ 54f79a4b6e9166bda91b5010088097ff3191bca2
# model.safetensors byte range 605772476-804291387, inclusive.
LAYER0_SHA256 = "5421eebf679014385121174513a102ae945bd704331be0d5dca768dca043ed03"


def released_weights(path, schema, expected_hash):
    path = Path(path)
    with path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == expected_hash
    weights = {}
    offset = 0
    for name, (shape, _) in sorted(schema.items()):
        weights[name] = np.memmap(path, mode="r", dtype="<f4", offset=offset, shape=tuple(shape))
        offset += weights[name].nbytes
    assert offset == path.stat().st_size
    return weights


def replay(tmp_path, *, rows, layers=None, artifact=None, velocity=False, action_io=None):
    torch = pytest.importorskip("torch")
    from torch.nn import functional as F

    prefix, heads, kv_heads, dim = 3, 32, 8, 128
    if velocity:
        graph, config, schema = velocity_circuit(rows - 1, prefix, layers=layers)
    else:
        graph, config, schema = build_stack(rows, prefix, layers=layers) if layers else build_circuit(rows, prefix)
    rng = np.random.default_rng(691)
    expert_schema = {name: shape for name, shape in schema.items() if name.startswith(EXPERT.removesuffix(".layers"))}
    weights = released_weights(artifact[0], expert_schema, artifact[1]) if artifact else {
        name: rng.standard_normal(shape, dtype=np.float32) * 0.025
        for name, (shape, _) in schema.items()
    }
    if action_io:
        weights.update(released_weights(action_io / "action-io.f32", {
            key: shape for key, shape in schema.items() if key.startswith("model.action_")
        }, "d7faeecf97c20637209cb9edb56c5b8a49b973e6daa0984dc5d36d0f7c239170"))
        weights.update(released_weights(action_io / "state-proj.f32", {
            key: shape for key, shape in schema.items() if key.startswith("model.state_proj.")
        }, "17e969db08dac571ead97212cabe66239f024a3c76baa65283b643315afabad6"))
    if velocity:
        fraction = torch.linspace(0, 1, 384, dtype=torch.float32)
        frequencies = (1 / (0.004 * 1000.0 ** fraction)) * (2 * np.pi)
        weights[FREQUENCY_WEIGHT] = frequencies.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)

    def input_value(name, std):
        values = rng.standard_normal(view(name).shape, dtype=np.float32) * std
        view(name)[:] = values
        return torch.from_numpy(values)

    if velocity:
        raw_state = input_value("robot_state", 0.2)
        raw_actions = input_value("noisy_actions", 0.35)
        time_value = 0.6
        view("time")[:] = time_value
    else:
        hidden = input_value("hidden", 0.35)
        condition = input_value("time_condition", 0.2)
    scopes = [f"layer_{layer}." for layer in range(layers)] if layers else [""]
    caches = [(input_value(scope + "prefix_key", 0.3), input_value(scope + "prefix_value", 0.25))
              for scope in scopes]
    angle = (torch.arange(rows) + 3)[:, None] * (10000 ** (-torch.arange(0, dim, 2) / dim))[None]
    cos, sin = angle.cos(), angle.sin()
    view("cosine")[:] = cos.numpy()
    view("sine")[:] = sin.numpy()
    view("expert_slots", np.int32)[:] = np.arange(32)
    # Prefix positions 0 and 1 are valid. Row 2 is padding. The state token
    # sees itself, while all action tokens see the full bidirectional suffix.
    ranges = view("ranges", np.int32)
    ranges[:] = [0, 2, prefix, prefix + rows]
    ranges[0, -1] = prefix + 1
    assert run(arena, len(arena)) == 0

    errors = {}

    def check(name, expected):
        actual = view(scope + name)
        expected = expected.numpy().reshape(actual.shape)
        errors[name] = float(np.max(np.abs(actual - expected)))
        if layers == 36 and (name == "hidden" or (scope and name in {"attention_residual", "mixture", "output"})):
            # FP32 residual streams accumulate in magnitude over 36 layers.
            # Bound row-relative infinity error and keep an absolute cap.
            delta = np.max(np.abs(actual - expected), axis=-1)
            row_scale = np.max(np.abs(expected), axis=-1)
            assert np.all(delta <= 2e-5 + 3e-5 * row_scale), (scope, name, errors[name])
            absolute_limit = 1e-3 if velocity else 2e-4
            assert errors[name] <= absolute_limit, (scope, name, errors[name])
        else:
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=3e-5, err_msg=scope + name)

    def weight(role):
        return torch.from_numpy(weights[f"{EXPERT}.{layer}.{role}"].copy())

    def project(x, role, bias=True):
        return F.linear(x, weight(role + ".weight"), weight(role + ".bias") if bias else None)

    # Publisher AdaRMSNorm and _layer_forward contracts. Run the attention
    # with PyTorch SDPA and a dense boolean mask independent of CKE's ranges.
    def adaptive_norm(x, role):
        norm = weight(role + ".weight") * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))
        result = (1 + project(condition, role + ".gamma")) * norm + project(condition, role + ".beta")
        check(role + ".normalized", norm)
        check(role, result)
        return result

    def rope(x):
        x = x.reshape(rows, -1, dim)
        low, high = x.chunk(2, dim=-1)
        return x * torch.cat((cos, cos), dim=-1)[:, None] + torch.cat((-high, low), dim=-1) * (
            torch.cat((sin, sin), dim=-1)[:, None]
        )

    scope = ""
    if velocity:
        def action_projection(x, stem):
            key = "model." + stem
            return F.linear(x, torch.from_numpy(weights[key + ".weight"].copy()),
                            torch.from_numpy(weights[key + ".bias"].copy()))

        phase = frequencies * time_value
        condition = torch.cat((phase.sin(), phase.cos()))[None]
        action = action_projection(raw_actions, "action_in_proj")
        action = torch.cat((action, condition.expand(rows - 1, -1)), dim=-1)
        action = action_projection(F.silu(action_projection(action, "action_time_mlp_in")), "action_time_mlp_out")
        hidden = torch.cat((action_projection(raw_state, "state_proj"), action), dim=0)
        check("time_condition", condition)
        check("hidden", hidden)
    state = hidden
    max_error = {}
    for layer, (scope, (prefix_key, prefix_value)) in enumerate(zip(scopes, caches, strict=True)):
        norm = adaptive_norm(state, "input_layernorm")
        query = rope(project(norm, "self_attn.q_proj"))
        key = torch.cat((prefix_key.reshape(prefix, kv_heads, dim), rope(project(norm, "self_attn.k_proj"))))
        value = torch.cat((prefix_value, project(norm, "self_attn.v_proj"))).reshape(prefix + rows, kv_heads, dim)
        check("query", query)
        check("cached_key", key)
        check("cached_value", value)
        mask = torch.ones((rows, prefix + rows), dtype=torch.bool)
        mask[:, 2] = False
        mask[0, prefix + 1:] = False
        def attention(q, k, v):
            context = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                v.transpose(0, 1)[None], mask, enable_gqa=True,
            )
            return context[0].transpose(0, 1).reshape(rows, heads * dim)

        context = attention(query, key, value)
        try:
            check("attention", context)
        except AssertionError:
            native_query = view(scope + "query").copy().reshape(query.shape)
            native_key = view(scope + "cached_key").copy().reshape(key.shape)
            native_value = view(scope + "cached_value").copy().reshape(value.shape)
            same_operands = attention(*(torch.from_numpy(t) for t in (native_query, native_key, native_value)))
            native = view(scope + "attention").copy()
            capture = tmp_path / f"attention-layer-{layer}.npz"
            np.savez(capture, query=native_query, key=native_key, value=native_value, mask=mask.numpy(),
                     generated=native, oracle_connected=context.numpy(), oracle_same_operands=same_operands.numpy())
            print({
                "layer": layer, "capture": str(capture),
                "connected_max_abs": errors["attention"],
                "same_operand_max_abs": float(np.max(np.abs(native - same_operands.numpy()))),
            }, flush=True)
            raise
        residual = project(context, "self_attn.o_proj", bias=False) + state
        check("attention_residual", residual)
        norm = adaptive_norm(residual, "post_attention_layernorm")

        logits = project(norm, "mlp.gate", bias=False)
        check("logits", logits)
        unbiased = logits.sigmoid()
        selected = (unbiased + weight("mlp.e_score_correction_bias")).topk(4, dim=-1).indices
        routes = unbiased.gather(-1, selected)
        routes = routes / (routes.sum(dim=-1, keepdim=True) + 1e-20) * 4
        np.testing.assert_array_equal(view(scope + "indices", np.int32), selected.numpy())
        check("route_weights", routes)
        gate, up, down = (weight(f"mlp.experts.{kind}_proj") for kind in ("gate", "up", "down"))
        mixture = torch.zeros_like(norm)
        for idx in selected.unique(sorted=True):
            row, route = torch.where(selected == idx)
            x = norm[row]
            expert = F.linear(F.silu(F.linear(x, gate[idx])) * F.linear(x, up[idx]), down[idx])
            mixture.index_add_(0, row, routes[row, route, None] * expert)
        shared = project(F.silu(project(norm, "mlp.shared_expert.gate_proj", bias=False)) *
                         project(norm, "mlp.shared_expert.up_proj", bias=False),
                         "mlp.shared_expert.down_proj", bias=False)
        check("mixture", mixture)
        state = (mixture + shared) + residual
        check("output", state)

        for key, value in errors.items():
            max_error[key] = max(max_error.get(key, 0.0), value)
    if layers:
        scope = ""
        gamma = torch.from_numpy(weights[EXPERT.removesuffix(".layers") + ".norm.weight"].copy())
        final = gamma * (state * torch.rsqrt(state.square().mean(-1, keepdim=True) + 1e-6))
        check("output", final)
        print(f"final RMSNorm max error={errors['output']:.9g}")
    print(f"{len(scopes)} layer(s) checkpoint errors={max_error}")

    if velocity:
        expected = action_projection(final[1:], "action_out_proj").numpy()
        ports = json.loads((tmp_path / "execution-bindings.json").read_text())["ports"]
        port = ports["velocity"]
        assert port["shape"] == [rows - 1, 55]
        assert port["slice"] == {"axis": 0, "start": 1, "length": rows - 1}
        assert ports[f"layer_{layers - 1}_prefix_key"]["shape"] == [prefix, kv_heads * dim]
        actual = np.frombuffer(arena, dtype=np.float32, count=port["elements"],
                               offset=port["offset"]).reshape(port["shape"])
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=3e-5)
        print(f"action velocity max error={np.max(np.abs(actual - expected)):.9g}")

    if layers == 36:
        start = time.perf_counter()
        assert run(arena, len(arena)) == 0
        print(f"warm generated expert circuit: {time.perf_counter() - start:.3f}s")
        return
    saved = view("output").copy()
    view(scopes[-1] + "prefix_value")[2] += 3
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), saved)
    view(scopes[-1] + "prefix_value")[0] += 0.125
    assert run(arena, len(arena)) == 0
    assert not np.array_equal(view("output"), saved)
    view(scopes[-1] + "prefix_value")[:] = prefix_value.numpy()
    ranges[0, -1] = prefix + rows + 1
    rejected = view("output").copy()
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), rejected)
    ranges[0, -1] = prefix + 1
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), saved)



def test_generated_two_layer_lingbot_stack(tmp_path):
    replay(tmp_path, rows=4, layers=2)


@pytest.mark.parametrize("released", [False, True])
def test_generated_lingbot_action_layer(tmp_path, released):
    directory = os.environ.get("CK_LINGBOT_ACTION_LAYER_SLICES")
    if released and not directory:
        pytest.skip("pinned RoboTwin layer-zero weights are required")
    artifact = (Path(directory) / "layer0-full.f32", LAYER0_SHA256) if released else None
    replay(tmp_path, rows=51 if released else 4, artifact=artifact)


def test_released_lingbot_action_stack(tmp_path):
    source = os.environ.get("CK_LINGBOT_ACTION_STACK_SLICE")
    if not source:
        pytest.skip("pinned 36-layer RoboTwin action expert is required")
    # Same checkpoint, byte range 605772476-7752456379, inclusive.
    digest = "7b95e8778f5980ae12a2dc2f4f9a85fe23f07a2ae60aa55f4b6847c214dec589"
    replay(tmp_path, rows=51, layers=36, artifact=(source, digest))



def test_released_lingbot_velocity(tmp_path):
    source = os.environ.get("CK_LINGBOT_ACTION_STACK_SLICE")
    io = os.environ.get("CK_LINGBOT_ACTION_LAYER_SLICES")
    if not source or not io:
        pytest.skip("pinned RoboTwin action expert and I/O projections are required")
    digest = "7b95e8778f5980ae12a2dc2f4f9a85fe23f07a2ae60aa55f4b6847c214dec589"
    replay(tmp_path, rows=51, layers=36, artifact=(source, digest), velocity=True, action_io=Path(io))

def test_generated_lingbot_velocity(tmp_path):
    replay(tmp_path, rows=4, layers=2, velocity=True)
