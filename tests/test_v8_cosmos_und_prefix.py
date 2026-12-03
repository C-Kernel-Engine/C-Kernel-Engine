"""Compare UND self-attention and the normalized prefix consumed by the action loop."""

import hashlib
import json
import os
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_cosmos_generator_block import bits, fixture_positions, reference_block, reference_norm
from tests.test_v8_cosmos_native_timestep import load_timestep_weights
from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED
from version.v8.scripts.build_cosmos_native_timestep_v8 import PUBLISHED_TIMESTEP_WEIGHTS, timestep_artifact
from version.v8.scripts.build_cosmos_und_prefix_v8 import UND_WEIGHTS, build_circuit
from version.v8.scripts.build_flow_unipc_v8 import fixed_schedule
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.xray_cosmos_bf16_v8 import trace


def released_weights(torch, directory, depth, schema):
    safe_open = pytest.importorskip("safetensors").safe_open
    path = Path(directory)
    index_file = path / "diffusion_pytorch_model.safetensors.index.json"
    assert hashlib.sha256(index_file.read_bytes()).hexdigest() == (
        "504ed8bf62349b2d0b6a8923a76157b670585da026d00d4d82a667ab02d3afda")
    index = json.loads(index_file.read_text())["weight_map"]
    aliases = {
        "ingress.weight": "action_proj_in.fc.weight", "ingress.bias": "action_proj_in.bias.weight",
        "readout.weight": "action_proj_out.fc.weight", "readout.bias": "action_proj_out.bias.weight",
        "modality_bias": "action_modality_embed", "norm_moe_gen.weight": "norm_moe_gen.weight",
    }
    if "und.embed_tokens.weight" in schema:
        aliases["und.embed_tokens.weight"] = "embed_tokens.weight"
    for layer in range(depth):
        scope = f"layer_{layer}." if depth > 1 else ""
        for prefix, table in (("", PUBLISHED), ("und.", UND_WEIGHTS)):
            for name, tensor in table.items():
                aliases[prefix + scope + name] = f"layers.{layer}.{tensor}"
    verified = {
        "diffusion_pytorch_model-00001-of-00002.safetensors": "99b0ff1f9dbdcb497fac16cbc0ebe33dee19653b4c182fa0d474433dcc845206",
        "diffusion_pytorch_model-00002-of-00002.safetensors": "1842fefdacd0dcbb8ab543b59848a0b696e0c9634676bc76db9e0c971fe328d5",
    }
    weights = {}
    for shard in sorted({index[k] for k in aliases.values()}):
        with (path / shard).open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == verified[shard]
        with safe_open(path / shard, framework="pt", device="cpu") as source:
            for key, name in aliases.items():
                if index[name] == shard:
                    weights[key] = source.get_tensor(name).reshape(schema[key][0])
                    assert weights[key].dtype == torch.bfloat16
    return weights


def reference_prefix(torch, observation, positions, geometry, depth, w, inv):
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    heads, kv_heads, dim = (geometry[key] for key in ("heads", "kv_heads", "dim"))
    phase = positions[:, :1].float() * inv
    for axis, pairs in enumerate(geometry["axis_pairs"], start=1):
        lanes = slice(axis, 3 * pairs, 3)
        phase[:, lanes] = positions[:, axis:axis + 1].float() * inv[lanes]
    c, s = ((op(phase).repeat(1, 2).bfloat16())[:, None] for op in (torch.cos, torch.sin))

    def rotate(x):
        left, right = x.chunk(2, dim=-1)
        return x * c + torch.cat((-right, left), dim=-1) * s

    for layer in range(depth):
        scope = "und." + (f"layer_{layer}." if depth > 1 else "")
        norm = reference_norm(torch, observation, w[scope + "input_layernorm.weight"])
        q = F.linear(norm, w[scope + "q_proj.weight"]).reshape(-1, heads, dim)
        k = F.linear(norm, w[scope + "k_proj.weight"]).reshape(-1, kv_heads, dim)
        v = F.linear(norm, w[scope + "v_proj.weight"]).reshape(-1, kv_heads, dim)
        cross_k = rotate(reference_norm(torch, k, w[scope + "k_norm.weight"]))
        q_rot, k_rot = rotate(q), rotate(k)
        with sdpa_kernel(SDPBackend.MATH):
            context = F.scaled_dot_product_attention(q_rot.transpose(0, 1),
                k_rot.repeat_interleave(heads // kv_heads, 1).transpose(0, 1),
                v.repeat_interleave(heads // kv_heads, 1).transpose(0, 1), is_causal=True)
        context = context.transpose(0, 1).reshape(-1, heads * dim)
        residual = observation + F.linear(context, w[scope + "o_proj.weight"])
        norm = reference_norm(torch, residual, w[scope + "post_attention_layernorm.weight"])
        observation = residual + F.linear(F.relu(F.linear(norm, w[scope + "up_proj.weight"])).square(),
                                          w[scope + "down_proj.weight"])
        yield scope, cross_k, v, observation, k_rot


@pytest.mark.parametrize("fixture", [
    "synthetic", "released_layer", "released_prompt", "released_stack", "released_first_step_xray",
])
def test_generated_und_prefix_and_action_loop(tmp_path, fixture):
    directory = os.environ.get("CK_COSMOS_GENERATOR_WEIGHT_DIR")
    publisher = os.environ.get("CK_COSMOS_REFERENCE")
    xray_dir = os.environ.get("CK_COSMOS_PREFIX_XRAY_DIR")
    first_step_only = fixture == "released_first_step_xray"
    if first_step_only and not xray_dir:
        pytest.skip("set CK_COSMOS_PREFIX_XRAY_DIR for the full-depth first-step capture")
    if fixture == "released_stack" and os.environ.get("CK_COSMOS_FULL_PREFIX_STACK") != "1":
        pytest.skip("full released Cosmos stack is opt-in")
    released = fixture != "synthetic"
    if released and (not directory or not publisher):
        pytest.skip("pinned Cosmos weights and scheduler source are required")

    torch = pytest.importorskip("torch")
    rows, width, action_width, banks, frequencies = (32, 2048, 64, 32, 128) if released else (5, 18, 7, 3, 8)
    depth = {"synthetic": 3, "released_layer": 1, "released_prompt": 1,
             "released_stack": 28, "released_first_step_xray": 28}[fixture]
    dim = 128 if released else 6
    token_ids = None
    vocabulary = None
    if fixture == "synthetic":
        vocabulary, token_ids = 11, [2, 7, 2, 3]
    elif fixture == "released_prompt":
        tokenizer_path = Path(directory).parent / "text_tokenizer/tokenizer.json"
        if not tokenizer_path.is_file():
            pytest.skip("pinned Cosmos tokenizer is required")
        assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == (
            "4dc692a99dca6d92a44e9529ffb53541eb79bb260eec7281bc51268c05d7311c")
        tokenizer = pytest.importorskip("tokenizers").Tokenizer.from_file(str(tokenizer_path))
        prompt = tokenizer.encode("Pick up the blue block.", add_special_tokens=False).ids
        token_ids = [tokenizer.token_to_id("<s>"), *prompt, tokenizer.token_to_id("<|im_end|>"),
                     tokenizer.token_to_id("<|vision_start|>")]
        assert token_ids == [1, 61083, 2015, 1278, 10991, 4950, 1046, 11, 20]
        vocabulary = tokenizer.get_vocab_size()
    prefix_rows = len(token_ids) if token_ids is not None else 4
    geometry = dict(width=width, heads=16 if released else 4, kv_heads=8 if released else 2,
                    dim=dim, inner=9216 if released else 19, axis_pairs=(20, 20) if released else (1, 1))
    graph, config, schema, times = build_circuit(depth, prefix_rows, rows, 4, 5.0, frequencies=frequencies,
                                                action_width=action_width, banks=banks, vocabulary=vocabulary,
                                                **geometry)
    if first_step_only:
        ops = graph["block_types"]["block"]["body"]["ops"]
        cut = next(i for i, op in enumerate(ops) if op["id"] == "step_0")
        del ops[cut + 1:]
        referenced = {name for op in ops for name in op.get("weight_refs", {}).values()}
        schema = {name: spec for name, spec in schema.items() if name in referenced}
    rng = torch.Generator().manual_seed(434)

    def value(shape, scale):
        return torch.randn(shape, generator=rng) * scale

    if released:
        weights = released_weights(torch, directory, depth, schema)
        time_weights = load_timestep_weights(directory)
    else:
        weights = {name: value(shape, 0.12).bfloat16() for name, (shape, kind) in schema.items() if kind == "BF16"}
        weights["readout.weight"].zero_()
        time_weights = {name: value(schema[name][0], 0.1).numpy() for name in PUBLISHED_TIMESTEP_WEIGHTS}

    inv = 1 / 100000000.0 ** (torch.arange(0, dim, 2).float() / dim)
    raw = {name: bits(torch, tensor) for name, tensor in weights.items()}
    raw.update(timestep_artifact(times, frequencies, time_weights))
    raw["inv_freq"] = inv.numpy()
    raw = {name: raw[name] for name in schema}
    target_isa = os.environ.get("CK_COSMOS_PREFIX_XRAY_ISA", "portable") if xray_dir else "portable"
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config,
                                                       target_isa=target_isa)
    initial = value((rows, action_width), 0.2)
    view("initial")[:] = initial.numpy()
    ids = torch.arange(rows, dtype=torch.int32) % banks
    view("domains", np.int32)[:] = ids.numpy()
    if token_ids is None:
        initial_und = value((prefix_rows, width), 0.25).bfloat16()
        view("und.input", np.uint16)[:] = bits(torch, initial_und)
        und_pos = fixture_positions(torch, 0, prefix_rows, True)
    else:
        view("und.token_ids", np.int32)[:] = token_ids
        initial_und = weights["und.embed_tokens.weight"][token_ids]
        und_pos = torch.arange(prefix_rows, dtype=torch.int32)[:, None].repeat(1, 3)
    view("und.positions", np.int32)[:] = und_pos.numpy()
    for row in range(prefix_rows):
        view("und.ranges", np.int32)[row] = [0, row + 1, row + 1, row + 1]
    pos = fixture_positions(torch, prefix_rows, rows, True)
    view("positions", np.int32)[:] = pos.numpy()
    view("ranges", np.int32)[:] = [0, rows + prefix_rows, rows + prefix_rows, rows + prefix_rows]
    start = perf_counter()
    assert run(arena, len(arena)) == 0
    duration = perf_counter() - start
    print(dict(fixture=fixture, native_seconds=duration), flush=True)
    if token_ids is not None:
        np.testing.assert_array_equal(view("und.input", np.uint16), bits(torch, initial_und))
    if xray_dir or not released:
        destination = (Path(xray_dir) if xray_dir else tmp_path / "xray") / fixture
        diagnostics = trace(torch, view, weights, geometry, depth=depth,
                            runtime=tmp_path / "generated.so", directory=destination)
        assert all(not check["different"] for edge in diagnostics["cache_edges"].values()
                   for check in edge.values()), diagnostics["cache_edges"]
        packet = diagnostics["first_projection_replay"]
        if packet is not None:
            assert packet["capture_reproduced"], packet
        attention = diagnostics["first_attention_replay"]
        assert attention["capture_reproduced"], attention
        print(dict(fixture=fixture, xray=str(destination), first_projection=packet,
                   first_attention=attention), flush=True)
    caches = []
    observations = []
    for scope, expect_k, expect_v, expect_und, raw_k in reference_prefix(
        torch, initial_und, und_pos, geometry, depth, weights, inv
    ):
        assert not torch.equal(expect_k, raw_k)
        layer_errors = {}
        for name, expected in (("cross_key", expect_k), ("v", expect_v), ("output", expect_und)):
            actual = (view(scope + name, np.uint16).astype(np.uint32) << 16).view(np.float32)
            layer_errors[name] = float(np.abs(actual - expected.reshape(actual.shape).float().numpy()).max())
            if depth < 28:
                np.testing.assert_allclose(actual, expected.reshape(actual.shape).float().numpy(),
                                           rtol=0.05, atol=0.002 if not released else 0.015, err_msg=scope+name)
        observations.append(layer_errors)
        caches.append((expect_k, expect_v))
    if not released:
        sigmas, _ = fixed_schedule(4, 5.0)
        reference = initial - sigmas[0] * weights["readout.bias"][ids].float()
        np.testing.assert_allclose(view("step_3_next_latent"), reference.numpy().reshape(-1), atol=2e-7)
        baseline = view("step_3_next_latent").copy()
        bound_ids = view("und.token_ids", np.int32)
        bound_ids[-1] = vocabulary
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("step_3_next_latent"), baseline)
        bound_ids[-1] = token_ids[-1]
        invalid = view("und.ranges", np.int32)
        invalid[-1, -1] += 1
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("step_3_next_latent"), baseline)
        invalid[-1, -1] -= 1
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("step_3_next_latent"), baseline)
        return

    pytest.importorskip("diffusers")
    from torch.nn import functional as F

    source = Path(publisher) / "cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "03aef1959f273b704ca4954f69b2a34df0fdd412f6acc8ab91625eeed78cf4fe"
    scheduler = runpy.run_path(str(source))["FlowUniPCMultistepScheduler"]()
    scheduler.set_timesteps(4, device="cpu", shift=5.0)

    def project(name, x):
        return (torch.bmm(x.unsqueeze(1), weights[name + ".weight"][ids]).squeeze(1) +
                weights[name + ".bias"][ids])

    def time_linear(layer, value):
        stem = f"time_embedder.linear_{layer}"
        return F.linear(value, torch.from_numpy(time_weights[stem + ".weight"]),
                        torch.from_numpy(time_weights[stem + ".bias"]))

    freqs = torch.exp(-np.log(10000.0) * torch.arange(frequencies, dtype=torch.float32) / frequencies)
    state = initial
    errors = []
    start = perf_counter()
    for step, timestep in enumerate(scheduler.timesteps):
        phase = timestep.float() * 0.001 * freqs
        t_emb = time_linear(2, F.silu(time_linear(1, torch.cat((phase.cos(), phase.sin()))[None]))).bfloat16()
        hidden = project("ingress", state.bfloat16()) + weights["modality_bias"] + t_emb
        for layer, (k, v) in enumerate(caches):
            scope = f"layer_{layer}." if depth > 1 else ""
            block = {name: weights[scope + name] for name in PUBLISHED}
            block["inv_freq"] = inv
            hidden = reference_block(torch, hidden, k, v, pos,
                                     dict(rows=rows, prefix_rows=prefix_rows, **geometry), block)["output"]
        velocity = project("readout", reference_norm(torch, hidden, weights["norm_moe_gen.weight"])).float()
        state = scheduler.step(velocity[None], timestep, state[None], return_dict=False)[0][0]
        errors.append(float(np.abs(view(f"step_{step}_next_latent") - state.numpy().reshape(-1)).max()))
        if first_step_only:
            break
    print(dict(fixture=fixture, pytorch_action_seconds=perf_counter()-start,
               action_max_abs=errors, prefix_max_abs=observations), flush=True)
    assert max(errors) <= 0.002, errors


@pytest.mark.parametrize("case, verdict", [
    ("same", "outputs_match"), ("upstream", "difference_already_present_at_input"),
    ("stale_oracle", "insufficient_capture"), ("stale_native", "insufficient_capture"),
])
def test_attention_attribution_uses_both_captures(tmp_path, case, verdict):
    pytest.importorskip("torch")
    from version.v8.scripts.xray_cosmos_bf16_v8 import ATTENTION_CONTRACT, ATTENTION_PROVIDER, diagnose_attention
    from version.v8.scripts.xray_operation_bundle_v8 import write_bundle

    axes = ("token", "head", "feature")
    shape = (1, 1, 2)
    values = np.ones(shape, dtype=np.float32)
    def operands(v):
        return {key: ((a.view(np.uint32) >> 16).astype(np.uint16), "bf16_bits", axes)
                for key, a in (("query", values), ("key", values), ("value", v))}

    def out(value):
        return value.reshape(1, 2).copy(), "fp32", ("token", "channel")

    def save(name, tensors):
        return write_bundle(tmp_path / name, operation="attention_ranges_checked", provider=ATTENTION_PROVIDER,
            contract=ATTENTION_CONTRACT, runtime=Path(__file__), context={"checkpoint": "fixture"},
            tensors=tensors, embed_runtime=True)

    native = save("native", {**operands(values), "ranges": (np.array([[0,1,1,1]], np.int32),
        "i32", ("token","bound")), "cke": out(values * (2 if case == "stale_native" else 1)),
        "oracle": out(values)})
    upstream = values * (2 if case == "upstream" else 1)
    other = save("connected", {**operands(upstream), "oracle": out(upstream * (3 if case == "stale_oracle" else 1))})
    assert diagnose_attention(native, tmp_path / "replay", other)["verdict"] == verdict
