"""Independent small numerical oracles for streamed checked providers."""

import ctypes as ct
import json
from pathlib import Path
import subprocess

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    target = tmp_path_factory.mktemp("checked") / "stream.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Werror",
            str(ROOT / "src/kernels/streamed_decoder_checked.c"),
            "-lm",
            "-o",
            target,
        ],
        check=True,
    )
    return ct.CDLL(str(target))


def invoke(lib, op, tensors, dims, bad=False):
    spec = json.loads(
        (ROOT / "version/v8/kernel_maps" / (op + "_checked.json")).read_text()
    )
    fn = getattr(lib, spec["impl"]["function"])
    args = []
    for tensor in tensors:
        assert tensor.is_contiguous()
        args.extend([ct.c_void_p(tensor.data_ptr()), ct.c_size_t(tensor.numel())])
    args.extend(ct.c_size_t(dims[k]) for k in spec["dims"])
    if bad:
        assert fn(*args) != 0
        return
    assert fn(*args) == 0
    for i in range(len(tensors)):
        invalid = args.copy()
        invalid[2 * i + 1] = ct.c_size_t(tensors[i].numel() - 1)
        assert fn(*invalid) != 0


def test_block_matvec(lib):
    rng = torch.Generator().manual_seed(813)
    n, k = 129, 256
    raw = torch.arange(n * k, dtype=torch.int64).byte().view(n, k)
    raw[(raw & 127) == 127] = 0
    x = torch.randn(k, generator=rng)
    scale = torch.rand(2, 2, generator=rng) + 0.1
    y = torch.empty(n)
    dims = dict(R=1, K=k, N=n, U=2, V=2)
    args = [x, raw, scale, y]
    invoke(lib, "block_e4m3_matvec", args, dims)
    w = raw.view(torch.float8_e4m3fn).float() * scale.repeat_interleave(128, 0)[
        :n
    ].repeat_interleave(128, 1)
    torch.testing.assert_close(
        y, (w.double() @ x.double()).float(), atol=7e-4, rtol=2e-5
    )
    scale[0, 1] = 0
    invoke(lib, "block_e4m3_matvec", args, dims, True)
    scale.fill_(1)
    raw[0, 0] = 127
    invoke(lib, "block_e4m3_matvec", args, dims, True)


def test_prefix_filter_and_route_accumulation(lib):
    torch.manual_seed(302)
    x = torch.randn(2, 40)
    gamma = torch.randn(32).bfloat16()
    out = torch.empty(2, 32)
    invoke(lib, "rms_prefix_f32", [x, gamma, out], dict(R=2, P=40, K=32))
    torch.testing.assert_close(
        out, torch.nn.functional.rms_norm(x[:, :32], (32,), gamma.float(), 1e-6)
    )
    history = torch.randn(3, 40)
    kernel = torch.randn(40, 4).bfloat16()
    z = torch.empty(40)
    candidate = torch.empty_like(history)
    invoke(
        lib,
        "conv4_silu_step",
        [x[0], history, kernel, z, candidate],
        dict(R=1, T=3, K=40, F=4),
    )
    window = torch.cat([history, x[:1]])
    torch.testing.assert_close(candidate, window[1:])
    torch.testing.assert_close(
        z, torch.nn.functional.silu((window.T * kernel.float()).sum(-1))
    )
    gain = torch.tensor([0.26])
    invoke(lib, "weighted_residual", [x[0], x[1], gain, z], dict(R=1, K=40))
    torch.testing.assert_close(z, x[0] + gain * x[1])


def test_channel_decay_with_nonzero_state(lib):
    torch.manual_seed(411)
    h, d = 3, 16
    q, k, v, f, g, bias = torch.randn(6, h, d)
    beta, a = torch.randn(2, h)
    state = torch.randn(h, d, d)
    gamma = torch.randn(d).bfloat16()
    y, new = torch.empty_like(v), torch.empty_like(state)
    args = [q, k, v, f, beta, g, state, bias, a, gamma, y, new]
    invoke(lib, "channel_delta_step", args, dict(R=1, H=h, D=d, W=h * d))
    q, k = [x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (q, k)]
    decayed = (
        state * torch.exp(-5 * torch.sigmoid((f + bias) * a.exp()[:, None]))[:, :, None]
    )
    delta = (v - (decayed * k[:, :, None]).sum(1)) * beta.sigmoid()[:, None]
    expected = decayed + k[:, :, None] * delta[:, None, :]
    torch.testing.assert_close(new, expected)
    z = (expected * q[:, :, None]).sum(1) / d**0.5
    torch.testing.assert_close(
        y, torch.nn.functional.rms_norm(z, (d,), gamma.float(), 1e-6) * g.sigmoid()
    )


@pytest.mark.parametrize("t,pos", [(4, 2), (2048, 2047), (8192, 8191), (32768, 32767)])
def test_mla_nonzero_position(lib, t, pos):
    torch.manual_seed(21)
    h = 3 if t == 4 else 1
    q = torch.randn(h, 192)
    latent = torch.randn(576)
    kv = torch.randn(h, 256)
    gate = torch.randn(h)
    position = torch.tensor([pos], dtype=torch.int32)
    cache = torch.randn(t, h, 320)
    new = torch.empty_like(cache)
    y = torch.empty(h, 128)
    args = [q, latent, kv, gate, position, cache, y, new]
    dims = dict(R=1, Q=h * 192, P=576, V=h * 256, H=h, C=t, S=h * 320, W=h * 128)
    invoke(lib, "mla_interleaved_step", args, dims)
    theta = pos * 6000000.0 ** (-torch.arange(32) / 32)

    def rope(x):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack(
            (a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()), -1
        ).flatten(-2)

    keys = torch.cat((kv[:, :128], rope(latent[-64:]).expand(h, -1), kv[:, 128:]), -1)
    expected = torch.cat((cache[:pos], keys[None]), 0)
    torch.testing.assert_close(new[:pos], cache[:pos], atol=0, rtol=0)
    torch.testing.assert_close(new[pos], keys)
    assert not new[pos + 1 :].any()
    query = torch.cat((q[:, :128], rope(q[:, 128:])), 1)
    scores = (expected[:, :, :192] * query).sum(-1) / 192**0.5
    torch.testing.assert_close(
        y,
        (scores.softmax(0)[:, :, None] * expected[:, :, 192:]).sum(0)
        * gate.sigmoid()[:, None],
    )
    position.fill_(t)
    invoke(lib, "mla_interleaved_step", args, dims, True)


def test_generated_head_literal_prediction_shape(tmp_path):
    """Exercise the integer shape literal in the real checked argmax ABI."""
    from version.v8.scripts.lingsante_native_v8 import stages
    from version.v8.scripts.validate_generated_entry_v8 import validate_entry

    stage = next(s for s in stages(2) if s.name == "head")
    stage.compile(tmp_path)
    folder = tmp_path / "head"
    circuit = json.loads((folder / "circuit.json").read_text())
    report = validate_entry(circuit, folder)
    assert len(report["calls"]) == 3
    assert report["calls"][-1]["id"] == "prediction"


def test_fp8_dispatch_preserves_scalar_order(tmp_path, lib):
    scalar_path = tmp_path / "scalar.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-std=c11",
            "-O3",
            "-fPIC",
            "-ffp-contract=off",
            "-DCK_E4M3_SCALAR",
            str(ROOT / "src/kernels/streamed_decoder_checked.c"),
            "-lm",
            "-o",
            scalar_path,
        ],
        check=True,
    )
    scalar = ct.CDLL(str(scalar_path))
    gen = torch.Generator().manual_seed(51)
    n, k = 137, 1280
    raw = torch.randint(0, 256, (n, k), generator=gen, dtype=torch.uint8)
    raw[(raw & 127) == 127] = 0
    x = torch.randn(k, generator=gen)
    scales = torch.rand(2, k // 128, generator=gen) + 0.01
    dims = dict(R=1, K=k, N=n, U=2, V=k // 128)
    a, b = torch.empty(n), torch.empty(n)
    for provider, out in [(scalar, a), (lib, b)]:
        invoke(provider, "block_e4m3_matvec", [x, raw, scales, out], dims)
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    for bad in [127, 255]:
        raw[-1, -1] = bad
        invoke(lib, "block_e4m3_matvec", [x, raw, scales, b], dims, True)


@pytest.mark.parametrize("fmt", ["iq1_s", "iq2_xxs", "iq3_xxs", "q4_k", "q6_k"])
def test_packed_stage_rejects_inconsistent_span(tmp_path, fmt):
    from version.v8.scripts.lingsante_native_v8 import stages
    from version.v8.scripts.validate_generated_entry_v8 import (
        validate_entry,
        expectations,
    )

    stage = next(g for g in stages(2, fmt) if g.name == "expert")
    stage.compile(tmp_path)
    folder = tmp_path / "expert"
    graph = json.loads((folder / "circuit.json").read_text())
    assert len(validate_entry(graph, folder)["calls"]) == 5
    node, _, _ = next(expectations(graph))
    node["params"]["call_constants"]["weight_bytes"] -= 1
    with pytest.raises(ValueError, match="inconsistent packed extent"):
        validate_entry(graph, folder)


def test_tls_loader_exception_is_interpreter_only(monkeypatch):
    from version.v8.scripts import native_execution_v8 as native

    def probe(path):
        return subprocess.CompletedProcess(
            [], 0, f"[Requesting program interpreter: {path}]", ""
        )

    monkeypatch.setattr(
        native.subprocess, "run", lambda *a, **kw: probe("/lib64/ld-linux-x86-64.so.2")
    )
    assert native.loader_dependencies() == {"ld-linux-x86-64.so.2"}
    monkeypatch.setattr(native.subprocess, "run", lambda *a, **kw: probe("relative.so"))
    assert not native.loader_dependencies()


def test_mixed_stitching_keeps_sensitive_weights():
    from version.v8.scripts.lingsante_native_v8 import stages

    model = {s.name: s.g.weights for s in stages(32768, "iq2_xxs", mixed=True)}
    for name in ("kda", "mla", "dense", "shared", "shared_clamped"):
        types = {dtype for _, dtype in model[name].values()}
        assert "Q4_K" in types and "I8" not in types
    assert model["mla"]["attention.g_proj.weight"][1] == "BF16"
    assert model["kda"]["attention.b_proj.weight"][1] == "BF16"
    assert model["head"]["lm_head.weight"][1] == "Q6_K"
    assert model["head"]["model.norm.weight"][1] == "BF16"
    for name in ("embedding", "router"):
        assert all(dtype in ("F32", "BF16") for _, dtype in model[name].values())
    for name in ("expert", "expert_clamped"):
        assert {dtype for _, dtype in model[name].values()} == {"IQ2_XXS"}


def test_generated_request_composition(tmp_path):
    """Resolve the real DSL with synthetic offsets. No checkpoint or model inference."""
    from math import prod
    from types import SimpleNamespace
    from version.v8.scripts.mapped_graph_v8 import stages, stored_bytes
    from version.v8.scripts.codegen_mapped_request_v8 import lower
    from version.v8.scripts.generated_composition_contract_v8 import (
        audit_generated_composition,
    )

    spec = json.loads(
        (ROOT / "version/v8/circuits/requests/lingsante.json").read_bytes()
    )
    cfg = dict(
        num_hidden_layers=5,
        num_experts=16,
        num_experts_per_tok=8,
        layer_group_size=2,
        first_k_dense_replace=2,
        share_expert_swiglu_limit_list=[0, 0, 0, 1, 0],
        expert_swiglu_limit_list=[0, 0, 1, 0, 0],
    )
    loaded = {}
    for decl in stages(spec, 3, "iq3_xxs", True):
        slots, weights = {}, {}
        offset = 64
        for name, buf in decl.g.buffers.items():
            size = prod(buf["shape"]) * 4
            slots[name] = dict(size=size, abs_offset=offset, dtype=decl.types[name])
            offset += size
        for name, (shape, dtype) in decl.g.weights.items():
            size = stored_bytes(shape, dtype)
            weights[name] = dict(size=size, abs_offset=offset, dtype=dtype)
            offset += size
        outputs = {
            k for op in decl.g.ops for k in op["graph_slots"]["outputs"].values()
        }
        loaded[decl.name] = SimpleNamespace(
            name=decl.name,
            graph=decl.g.finish().circuit,
            slots=slots,
            weights=weights,
            size=offset,
            outputs=outputs,
            external=set(slots) - outputs,
        )

    def generate(n=3, fmt="iq3_xxs"):
        return lower(spec, cfg, loaded, "config", fmt, n, None)

    src, info, plan = generate()
    assert info["groups"] == [2, 3, 4]
    assert [n["stage"] for n in info["nodes"] if n.get("id") == "a"] == [
        "kda",
        "mla",
        "kda",
        "mla",
        "kda",
    ]
    assert [n["stage"] for n in info["nodes"] if n["bank"] == "*"] == [
        "expert_clamped",
        "expert",
        "expert",
    ]
    assert len(plan["layer_bytes"]) == 3
    assert audit_generated_composition(**info["composition"])["structural"] == "PASS"
    source = tmp_path / "request.c"
    source.write_text(src)
    subprocess.run(
        [
            "cc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            "-fsyntax-only",
            "-I",
            str(ROOT / "version/v8/src"),
            str(source),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="context"):
        generate(4)
    with pytest.raises(ValueError, match="requested format"):
        generate(fmt="iq1_s")
    loaded["head"].slots["hidden"]["dtype"] = "i32"
    with pytest.raises(ValueError, match="port mismatch"):
        generate()


@pytest.mark.parametrize("name", ["kda", "mla", "expert"])
def test_generated_mapped_provider(tmp_path, name):
    """Replay real checked entries with nonzero residuals and a failed projection."""
    from version.v8.scripts.lingsante_native_v8 import stages
    from version.v8.scripts.mapped_stage_v8 import Stage

    decl = next(stage for stage in stages(2) if stage.name == name)
    decl.compile(tmp_path)
    stage = Stage(tmp_path / name)
    arena = stage.allocate()

    def view(slot):
        return (ct.c_float * (slot["size"] // 4)).from_address(arena + slot["abs_offset"])

    scales = [view(w) for key, w in stage.weights.items() if key.endswith("weight_scale_inv")]
    for values in scales:
        values[:] = [1.0] * len(values)
    residual, output = ("running", "accum") if name == "expert" else ("hidden", "skip_sum")
    source = view(stage.slots[residual])
    source[:] = [float(i % 13 - 6) for i in range(len(source))]
    if name == "expert":
        view(stage.slots["route"])[0] = 0.5
    assert stage.fn(arena, stage.size) == 0
    assert view(stage.slots[output])[:] == source[:]
    scales[0][0] = 0.0
    assert stage.fn(arena, stage.size) != 0
