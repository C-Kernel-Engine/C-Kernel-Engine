"""Independent BF16 replay of the generated REKI action-expert stack."""

import os
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_reki_adaptive_norm import bits, released_checkpoint
from version.v8.scripts.build_reki_action_stack_v8 import build_circuit, fill_ranges
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def torch_stack(torch, hidden, source, inputs, weights, *, rows, registers, prior, heads, dim, rotary, layers,
                cross_cache=None):
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def normalize(x, gain, shift=0):
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1e-6) * (1 + gain.float()) + shift).bfloat16()

    def adaptive(x, gain, condition):
        scale, shift, gate = condition.unbind()
        norm = torch.cat((normalize(x[:registers], gain), normalize(x[registers:], scale, shift.float())))
        gates = torch.cat((torch.ones_like(x[:registers]), gate.expand_as(x[registers:])))
        return norm, gates

    def rotate(x, tag):
        y = x.reshape(-1, heads, dim)
        half = rotary // 2
        cos, sin = (inputs[tag + "_" + key][:, None, :] for key in ("cos", "sin"))
        a, b = y[..., :half], y[..., half:rotary]
        return torch.cat((a * cos - b * sin, b * cos + a * sin, y[..., rotary:]), dim=-1).reshape(x.shape)

    checkpoints = {}
    for layer in range(layers):
        prefix = f"layers.{layer}."
        for name, data, pe, source_pe, norm_suffix in (
            ("self_attn", None, "self", "self", "input_layernorm"),
            ("cross_attn", source, "cross", "source", "cross_attn_layernorm"),
        ):
            tag = prefix + name
            h, gate = adaptive(hidden, weights[prefix + norm_suffix + ".register_weight"],
                               inputs[tag + ".modulation"])
            src = h if data is None else data

            def linear(role, x):
                return F.linear(x, weights[tag + "." + role + "_proj.weight"])

            def head_norm(role, x):
                return normalize(x.reshape(-1, dim), weights[tag + "." + role + "_norm.weight"]).reshape(x.shape)

            q = rotate(head_norm("q", linear("q", h)), pe)
            cached = cross_cache.get(tag) if data is not None and cross_cache is not None else None
            if cached is None:
                key = head_norm("k", linear("k", src))
                v = linear("v", src)
                k = rotate(key, source_pe)
                if data is not None and cross_cache is not None:
                    cross_cache[tag] = key, k, v
            else:
                key, k, v = cached
            checkpoints[tag + ".k_norm"] = key
            checkpoints[tag + ".v_proj"] = v
            if data is None and prior:
                k = torch.cat((rotate(inputs[tag + ".prior_k"], "prior"), k))
                v = torch.cat((inputs[tag + ".prior_v"], v))
            mask = torch.ones((rows, len(k)), dtype=torch.bool)
            if data is None:
                mask[:registers, prior + registers:] = False

            def to_heads(x):
                return x.reshape(-1, heads, dim).transpose(0, 1)

            with sdpa_kernel(SDPBackend.MATH):
                context = F.scaled_dot_product_attention(
                    to_heads(q), to_heads(k), to_heads(v), attn_mask=mask,
                ).transpose(0, 1).reshape(rows, -1)
            checkpoints[tag + ".context"] = context
            hidden = hidden + gate * linear("o", context)
            checkpoints[tag + ".residual"] = hidden

        h, gate = adaptive(hidden, weights[prefix + "post_attention_layernorm.register_weight"],
                           inputs[prefix + "ff.modulation"])
        a, b = (F.linear(h, weights[prefix + "mlp." + role + "_proj.weight"]) for role in ("gate", "up"))
        hidden = hidden + gate * F.linear(F.silu(a) * b, weights[prefix + "mlp.down_proj.weight"])
        checkpoints[prefix + "ff.output"] = hidden
    return checkpoints


def run_stack(folder, torch, graph, config, schema, weights, *, rows, registers, prior, source_rows,
              heads, dim, rotary, layers, released=None):
    run, arena, view, _ = compile_checked_weight_graph(
        folder, graph, {name: bits(value, torch) for name, value in weights.items()},
        schema, source_config=config,
    )
    rng = torch.Generator().manual_seed(427)
    inputs = {}
    for op in graph["block_types"]["block"]["body"]["ops"]:
        for ref in op["graph_slots"]["inputs"].values():
            if not ref.startswith("external:"):
                continue
            name = ref.removeprefix("external:")
            if name in inputs or name.endswith("_ranges"):
                continue
            shape = graph["activation_buffers"][name]["shape"]
            inputs[name] = (torch.randn(shape, generator=rng) * 0.2).bfloat16()
    for tag in ("self", "cross", "prior", "source"):
        name = tag + "_cos"
        if name in inputs:
            angles = torch.randn(inputs[name].shape, generator=rng)
            inputs[name] = angles.cos().bfloat16()
            inputs[tag + "_sin"] = angles.sin().bfloat16()
    if released is not None:
        register_weights, conditioning = released
        inputs["input"][:registers] = register_weights
        for name, (dense, bias) in conditioning.items():
            condition = (torch.randn((1, dense.shape[1]), generator=rng) * 0.2).bfloat16()
            inputs[name] = torch.nn.functional.linear(condition, dense, bias).reshape(inputs[name].shape)
    for name, value in inputs.items():
        view(name, np.uint16)[:] = bits(value, torch)
    own, cross = fill_ranges(rows, registers, prior, source_rows)
    view("self_ranges", np.int32)[:] = own
    view("cross_ranges", np.int32)[:] = cross
    assert run(arena, len(arena)) == 0

    start = perf_counter()
    assert run(arena, len(arena)) == 0
    native_seconds = perf_counter() - start
    start = perf_counter()
    expected = torch_stack(torch, inputs["input"], inputs["vlm"], inputs, weights,
                           rows=rows, registers=registers, prior=prior, heads=heads, dim=dim,
                           rotary=rotary, layers=layers)
    torch_seconds = perf_counter() - start
    metrics = {}
    for name, value in expected.items():
        actual = (view(name, np.uint16).astype(np.uint32) << 16).view(np.float32)
        diff = actual.astype(np.float64) - value.float().numpy()
        if released is None:
            np.testing.assert_allclose(actual, value.float().numpy(), rtol=0.05, atol=0.009, err_msg=name)
        metrics[name] = (float(np.abs(diff).max()), float(np.sqrt(np.mean(diff ** 2))))

    final = view(f"layers.{layers - 1}.ff.output", np.uint16)
    baseline = final.copy()
    view("input", np.uint16)[registers:] = bits(-inputs["input"][registers:], torch)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(final[:registers], baseline[:registers])
    assert np.any(final[registers:] != baseline[registers:])

    view("input", np.uint16)[:] = bits(inputs["input"], torch)
    view("self_ranges", np.int32)[0, 1] = rows + prior + 1
    rejected = final.copy()
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(final, rejected)
    view("self_ranges", np.int32)[:] = own
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(final, baseline)
    return metrics, native_seconds, torch_seconds


@pytest.mark.parametrize("layers,prior", [(1, 0), (2, 6)])
def test_generated_expert_stack(tmp_path, layers, prior):
    torch = pytest.importorskip("torch")
    dims = dict(rows=5, register_rows=3, prior_rows=prior, source_rows=7,
                width=16, source_width=13, heads=2, inner=23, rotary_dim=4, layers=layers)
    graph, config, schema = build_circuit(**dims)
    rng = torch.Generator().manual_seed(76)
    weights = {name: (torch.randn(shape, generator=rng) * 0.15).bfloat16()
               for name, (shape, _) in schema.items()}
    run_stack(tmp_path, torch, graph, config, schema, weights, rows=5, registers=3,
              prior=prior, source_rows=7, heads=2, dim=8, rotary=4, layers=layers)


@pytest.mark.parametrize("layers", [1, 10])
def test_libero_released_stack(tmp_path, released_checkpoint, layers, record_property):
    if layers == 10 and os.environ.get("CK_REKI_STACK_ACCEPTANCE") != "1":
        pytest.skip("set CK_REKI_STACK_ACCEPTANCE=1 to run the released ten-layer gate")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    dims = dict(rows=42, register_rows=32, prior_rows=0, source_rows=13,
                width=768, source_width=2048, heads=12, inner=3072, rotary_dim=64, layers=layers)
    graph, config, schema = build_circuit(**dims)
    prefix = "model.vlm_with_expert.action_expert."
    checkpoint, _ = released_checkpoint
    with safe_open(checkpoint, framework="pt", device="cpu") as f:
        weights = {name: f.get_tensor(prefix + name) for name in schema}
        learned = f.get_tensor(prefix + "registers")
        conditioning = {}
        for layer in range(layers):
            for role, norm in (("self_attn", "input_layernorm"),
                               ("cross_attn", "cross_attn_layernorm"), ("ff", "post_attention_layernorm")):
                dense = prefix + f"layers.{layer}.{norm}.dense."
                conditioning[f"layers.{layer}.{role}.modulation"] = (
                    f.get_tensor(dense + "weight"), f.get_tensor(dense + "bias"),
                )
    metrics, native_seconds, torch_seconds = run_stack(tmp_path, torch, graph, config, schema, weights, rows=42, registers=32,
                        prior=0, source_rows=13, heads=12, dim=64, rotary=64, layers=layers,
                        released=(learned, conditioning))
    max_abs, rmse = metrics[f"layers.{layers - 1}.ff.output"]
    record_property("final_max_abs", max_abs)
    record_property("final_rmse", rmse)
    print(f"released stack layers={layers} {max_abs=} {rmse=} {native_seconds=} {torch_seconds=}", flush=True)
    print({name: error for name, error in metrics.items() if name.endswith((".residual", ".output"))}, flush=True)
    assert max_abs <= 0.25 and rmse <= 0.015, metrics


@pytest.mark.parametrize("registers,prior,steps", [(3, 2, 1), (0, 5, 1), (3, 2, 10), (3, 0, 2), (3, 2, 2)])
def test_generated_euler_action_step(tmp_path, registers, prior, steps):
    torch = pytest.importorskip("torch")
    from version.v8.scripts.build_reki_flow_step_v8 import build_circuit as flow_step
    from version.v8.scripts.build_reki_flow_schedule_v8 import build_circuit as schedule
    from version.v8.scripts.build_reki_cached_schedule_v8 import build_circuit as cached_schedule

    width, actions, dim, layers, source_rows, act_width = 16, 2, 8, 2, 7, 5
    rows = registers + actions
    geometry = dict(register_rows=registers, prior_rows=prior, source_rows=source_rows,
                    action_width=act_width, valid_action_width=3, width=width, source_width=13,
                    heads=2, inner=23, rotary_dim=4, layers=layers)
    if steps == 1:
        graph, config, schema = flow_step(actions, **geometry)
    else:
        builder = cached_schedule if steps == 2 else schedule
        graph, config, schema = builder(steps, actions, **geometry)
        ops = graph["block_types"]["block"]["body"]["ops"]
        for layer in range(layers):
            tag = f"layers.{layer}.cross_attn"
            for suffix in ("k_proj", "k_rot", "v_proj"):
                assert sum(op["id"].endswith(f"{tag}.{suffix}") for op in ops) == 1
    rng = torch.Generator().manual_seed(795)
    weights = {
        name: value.bfloat16() if dtype == "BF16" else value
        for name, (shape, dtype) in schema.items()
        for value in [torch.randn(shape, generator=rng) * 0.2]
    }
    weights["action_mask"] = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph,
        {name: bits(value, torch) if schema[name][1] == "BF16" else value.numpy()
         for name, value in weights.items()},
        schema, source_config=config,
    )
    inputs = {}
    for op in graph["block_types"]["block"]["body"]["ops"]:
        for ref in op["graph_slots"]["inputs"].values():
            if not ref.startswith("external:"):
                continue
            name = ref.removeprefix("external:")
            if name in inputs or name.endswith("_ranges"):
                continue
            shape = graph["activation_buffers"][name]["shape"]
            tensor = torch.randn(shape, generator=rng) * 0.2
            if config["activation_buffer_dtypes"][name] == "bf16":
                tensor = tensor.bfloat16()
                view(name, np.uint16)[:] = bits(tensor, torch)
            else:
                view(name, np.float32)[:] = tensor.numpy()
            inputs[name] = tensor
    dt = -0.1
    view("dt")[:] = dt
    own, cross = fill_ranges(rows, registers, prior, source_rows)
    view("self_ranges", np.int32)[:] = own
    view("cross_ranges", np.int32)[:] = cross
    if steps == 2:
        continuation_own, continuation_cross = fill_ranges(actions, 0, prior + registers, source_rows)
        view("continuation_self_ranges", np.int32)[:] = continuation_own
        view("continuation_cross_ranges", np.int32)[:] = continuation_cross
    assert run(arena, len(arena)) == 0

    def project(source, name):
        return torch.nn.functional.linear(source, weights[name + ".weight"], weights[name + ".bias"])

    x = inputs["latent"]
    for index in range(steps):
        condition = inputs if steps == 1 else {
            (name.removeprefix(f"step_{index}.") if name.startswith(f"step_{index}.") else name): value
            for name, value in inputs.items()
            if not name.startswith("step_") or name.startswith(f"step_{index}.")
        }
        x = x * weights["action_mask"]
        hidden = project(x, "action_in_proj").bfloat16()
        if registers:
            hidden = torch.cat((inputs["registers"], hidden))
        expected = torch_stack(torch, hidden, inputs["vlm"], condition, weights,
                               rows=rows, registers=registers, prior=prior, heads=2, dim=dim, rotary=4, layers=layers)
        result = expected[f"layers.{layers - 1}.ff.output"][registers:].float()
        scale, shift, _ = condition["final_modulation"].float().unbind()
        rms = result * torch.rsqrt(result.square().mean(-1, keepdim=True) + 1e-6)
        normalized = (rms * (1 + scale) + shift).bfloat16()
        x = x + dt * project(normalized.float(), "action_out_proj")
    output = graph["execution_exports"]["ports"]["next_latent"]["buffer"]
    np.testing.assert_allclose(view(output), x.numpy(), rtol=0.01, atol=0.002)
    baseline = view(output).copy()
    view("dt")[:] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view(output), baseline)
    view("dt")[:] = dt
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view(output), baseline)


def test_generated_two_observations_carry_registers(tmp_path):
    torch = pytest.importorskip("torch")
    from version.v8.scripts.build_reki_flow_schedule_v8 import build_two_observation_circuit

    actions, registers, width, source_rows = 2, 3, 16, 7
    graph, config, schema = build_two_observation_circuit(
        2, actions, register_rows=registers, source_rows=source_rows,
        action_width=5, width=width, source_width=13, heads=2, inner=23, rotary_dim=4, layers=1,
    )
    rng = torch.Generator().manual_seed(804)
    weights = {}
    for name, (shape, dtype) in schema.items():
        value = torch.randn(shape, generator=rng) * 0.25
        weights[name] = bits(value.bfloat16(), torch) if dtype == "BF16" else value.numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    inputs = {
        ref.removeprefix("external:")
        for op in graph["block_types"]["block"]["body"]["ops"]
        for ref in op["graph_slots"]["inputs"].values()
        if ref.startswith("external:")
    }
    assert not any(name.endswith((".prior_k", ".prior_v")) for name in inputs)
    for name in sorted(inputs):
        dtype = config["activation_buffer_dtypes"][name]
        shape = graph["activation_buffers"][name]["shape"]
        if dtype == "i32":
            continue
        value = torch.randn(shape, generator=rng) * 0.3
        if dtype == "bf16":
            view(name, np.uint16)[:] = bits(value.bfloat16(), torch)
        else:
            view(name)[:] = value.numpy()
    for index in range(2):
        first, cross = fill_ranges(actions + registers, registers, index * registers, source_rows)
        view(f"frame_{index}.self_ranges", np.int32)[:] = first
        view(f"frame_{index}.cross_ranges", np.int32)[:] = cross
        view(f"frame_{index}.dt")[:] = -0.5
    assert run(arena, len(arena)) == 0
    for role, src in (("k", "k_norm"), ("v", "v_proj")):
        np.testing.assert_array_equal(
            view(f"frame_0.exported.layers.0.self_attn.prior_{role}", np.uint16),
            view(f"frame_0.step_0.layers.0.self_attn.{src}", np.uint16)[:registers],
        )
    output = view("frame_1.step_1.next_latent")
    original = output.copy()
    first_registers = view("frame_0.registers", np.uint16)
    initial = first_registers.copy()
    first_registers[:] = bits((torch.randn(first_registers.shape, generator=rng) * 4).bfloat16(), torch)
    assert run(arena, len(arena)) == 0
    assert np.any(output != original)
    first_registers[:] = initial
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, original)


@pytest.mark.parametrize(("width", "channels"), [(40, 32), (1024, 512)])
def test_packed_projection_through_generated_c(tmp_path, monkeypatch, width, channels):
    torch = pytest.importorskip("torch")
    import json
    from pathlib import Path

    from version.v8.scripts.reki_projection_layout_v8 import declare_projection, pack_weight
    from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists() or "avx512_bf16" not in cpuinfo.read_text():
        pytest.skip("packed projection requires AVX-512 BF16")
    rows = 7
    monkeypatch.setenv("CK_NUM_THREADS", "4")
    graph = projection_graph(rows, width, channels)
    node = graph["block_types"]["block"]["body"]["ops"][0]
    declare_projection(node)
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
        "head_dim": width, "intermediate_size": channels, "context_length": rows,
        "activation_buffer_dtypes": {"input": "bf16", "output": "bf16"},
    }
    rng = torch.Generator().manual_seed(638)
    weight = (torch.randint(-9, 10, (channels, width), generator=rng).float() / 16).bfloat16()
    source = (torch.randint(-9, 10, (rows, width), generator=rng).float() / 16).bfloat16()
    name = "projection.weight"
    original = bits(weight, torch).copy()
    packed = pack_weight(original)
    assert np.any(original != packed)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {name: packed}, {name: ([channels, width], "BF16")},
        source_config=config,
    )
    view("input", np.uint16)[:] = bits(source, torch)
    assert run(arena, len(arena)) == 0
    expected = bits(torch.nn.functional.linear(source, weight), torch)
    np.testing.assert_array_equal(view("output", np.uint16), expected)
    view("input", np.uint16)[0, 0] = 0x7FC0
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output", np.uint16), expected)
    view("input", np.uint16)[:] = bits(source, torch)
    layout = json.loads((tmp_path / "layout.json").read_text())
    entry = next(item for item in layout["memory"]["weights"]["entries"] if item["name"] == name)
    live = np.ndarray(packed.shape, np.uint16, buffer=arena, offset=entry["abs_offset"])
    live[-1, -1] = 0x7F80
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(view("output", np.uint16), expected)
    live[-1, -1] = packed[-1, -1]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output", np.uint16), expected)
    np.testing.assert_array_equal(original, bits(weight, torch))
    with pytest.raises(ValueError, match="output tiles"):
        pack_weight(original[:-1])
