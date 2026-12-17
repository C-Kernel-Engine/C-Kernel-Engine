"""Exercise the complete generated single-query reduction path, including MoE."""
import hashlib

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_dense_prefill import oracle_block
from tests.test_v8_unlimited_ocr_routed_prefill import oracle_moe
from tests.test_v8_unlimited_ocr_prefill_logits import build
from version.v8.scripts.unlimited_ocr_reader_v8 import bits
from version.v8.scripts.unlimited_ocr_decoder_v8 import unlimited_ocr_cached_logits_circuit


def test_decode_reduction_selection():
    with pytest.raises(ValueError, match="multiples of 64"):
        unlimited_ocr_cached_logits_circuit(64, width=48, heads=2, tree64=True)
    graph = unlimited_ocr_cached_logits_circuit(64)
    assert all("tree64" not in op["kernel"] and "lanes8" not in op["kernel"]
               for op in graph["block_types"]["block"]["body"]["ops"])


POSITIONS = (512, 513, 514, 515, 621, 625)


def _synthetic_case(experts):
    """Regenerate the same weights and live cache spans in both processes."""
    rng = np.random.default_rng(237)
    width, heads, inner, vocab = 1280, 10, 64, 256

    def matrix(*shape):
        return bits(rng.normal(0, 0.025, shape).astype(np.float32))

    layers = []
    for i in range(2):
        w = {name + ".weight": bits(np.ones(width))
             for name in ("input_layernorm", "post_attention_layernorm")}
        w.update({"self_attn." + role + "_proj.weight": matrix(width, width)
                  for role in ("q", "k", "v", "o")})
        if i:
            w.update({"mlp.gate.weight": rng.normal(0, 0.1, (experts, width)).astype(np.float32),
                      "mlp.experts.gate_up": matrix(experts, 2*inner, width),
                      "mlp.experts.down": matrix(experts, width, inner)})
        stem = "mlp.shared_experts." if i else "mlp."
        for role in ("gate", "up", "down"):
            w[stem + role + "_proj.weight"] = matrix(width, 2*inner) if role == "down" else matrix(2*inner, width)
        layers.append(w)
    weights = {f"layers.{i}.{name}": v for i, layer in enumerate(layers) for name, v in layer.items()}
    weights.update({"norm.weight": bits(np.ones(width)), "lm_head.weight": matrix(vocab, width)})

    def inputs():
        for pos in POSITIONS:
            token = matrix(1, width)
            yield pos, token, [[matrix(pos, width) for _ in range(2)] for _ in layers]

    return layers, weights, inputs()


def _router_projection(torch, x, gate):
    """Specify the eight-lane GEMV independently of BLAS CPU dispatch.

    BF16 times FP32 is exact in FP64. Round each accumulated product once
    to FP32, then reduce adjacent pairs across the two four-lane halves.
    """
    products = (x.double()[:, None, :] * gate.double()).unflatten(-1, (-1, 8))
    lanes = torch.zeros_like(products[:, :, 0], dtype=torch.float32)
    for chunk in products.unbind(2):
        lanes = (lanes + chunk).float()
    pairs = lanes[..., ::2] + lanes[..., 1::2]
    halves = pairs[..., :2] + pairs[..., 2:]
    return halves[..., 0] + halves[..., 1]


def _write_oracle(experts, path):
    import torch

    layers, weights, inputs = _synthetic_case(experts)
    results = {}
    for pos, token, history in inputs:
        x = torch.from_numpy(token).view(torch.bfloat16)
        position = torch.tensor([pos], dtype=torch.float32)
        routes = []
        for i, layer in enumerate(layers):
            cache = [torch.from_numpy(v.reshape(pos, 10, 128)).view(torch.bfloat16).transpose(0, 1)
                     for v in history[i]]

            def routed(h):
                result, ids, scores, _ = oracle_moe(torch, h, layer, router_projection=_router_projection)
                routes.append((ids.numpy(), scores.numpy()))
                return result

            x, cosine, sine = oracle_block(torch, x, layer, position, ffn=routed if i else None,
                                          cache=cache, ring=(pos, 1, 0))
        y = x.float()
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        head = torch.from_numpy(weights["lm_head.weight"]).view(torch.bfloat16)
        results[f"cosine_{pos}"] = cosine.view(torch.uint16).numpy()
        results[f"sine_{pos}"] = sine.view(torch.uint16).numpy()
        results[f"ids_{pos}"], results[f"scores_{pos}"] = routes[0]
        results[f"logits_{pos}"] = torch.nn.functional.linear(y, head).float().numpy()
    # Freeze the unmodified torch.nn.functional.linear oracle from d2920caa2
    # (i7-14700T, torch 2.12.1 CPU). The portable reference must reproduce
    # all original route IDs, probabilities and logits bit for bit.
    digest = hashlib.sha256()
    for pos in POSITIONS:
        for key in ("ids", "scores", "logits"):
            digest.update(results[f"{key}_{pos}"].tobytes())
    assert digest.hexdigest() == {
        8: "785514df3df5e0c75c5031fe26d91ced8988a125db9d9de19f9db545c8aaa2fd",
        64: "1ea19266f5b50337784b70945bb5579cabc959c17b6db8b7a112e599285fe57d",
    }[experts]
    np.savez(path, **results)


@pytest.mark.parametrize("experts", [8, 64])
def test_generated_single_query_against_torch(tmp_path, experts):
    import os
    import subprocess
    import sys

    pytest.importorskip("torch")
    # CPU dispatch is fixed at torch import. Isolate this oracle so other
    # provider tests keep their own CPU settings regardless of test order.
    reference = tmp_path / "reference.npz"
    subprocess.run(
        [sys.executable, "-c",
         "import sys; from tests.test_v8_decoder_reductions import _write_oracle; "
         "_write_oracle(int(sys.argv[1]), sys.argv[2])", str(experts), str(reference)],
        env=dict(os.environ, ATEN_CPU_CAPABILITY="avx2", DNNL_MAX_CPU_ISA="AVX2",
                 MKL_ENABLE_INSTRUCTIONS="AVX2", OMP_NUM_THREADS="2"),
        check=True,
    )
    _, weights, inputs = _synthetic_case(experts)
    capacity = 640
    graph = unlimited_ocr_cached_logits_circuit(capacity, 1280, 10, 128, 64,
                                                experts, 6, 2, 256, tree64=True)
    fn, arena, view, _ = build(tmp_path, graph, weights, 1, 1280, 10, 128)
    with np.load(reference) as expected:
        for pos, token, history in inputs:
            view("hidden", np.uint16)[:] = token
            for i, pair in enumerate(history):
                for kind, values in zip(("past_key", "past_value"), pair):
                    buf = view((f"layer_{i}__" if i else "") + kind, np.uint16)
                    buf[:] = bits(np.ones_like(buf, dtype=np.float32))
                    buf[:pos] = values
            for key in ("cosine", "sine"):
                view(key, np.uint16)[:] = expected[f"{key}_{pos}"]
            view("ranges", np.int32)[:] = (0, pos, capacity, capacity+1)
            assert fn(arena, len(arena)) == 0
            for key, actual in (("ids", view("moe_ids", np.int32)),
                                ("scores", view("moe_scores")), ("logits", view("logits"))):
                target = expected[f"{key}_{pos}"]
                np.testing.assert_array_equal(actual.reshape(target.shape), target, err_msg=f"{key} at {pos}")


def test_favicon_continuations_from_one_reference_cache(tmp_path, request):
    """Freeze only the incoming prefill. Never feed Torch's updated K/V back into C."""
    import json
    import os
    from pathlib import Path

    checkpoint = os.getenv("CK_UNLIMITED_SVG_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_SVG_CHECKPOINT for the pinned 385-step replay")
    import cairosvg
    import torch
    from version.v8.scripts.unlimited_ocr_reader_v8 import Reader, checkpoint_tensors, rotation_tables
    from version.v8.scripts.unlimited_ocr_weights_v8 import decoder_layer

    root = Path(__file__).resolve().parents[1]
    fixture = root / "tests/fixtures/v8/unlimited_svg_favicon_inputs.json"
    ids = json.loads(fixture.read_text())["token_ids"]
    assert len(ids) == 386 and ids[-1] == 1
    source = tmp_path / "ck.png"
    cairosvg.svg2png(url=str(root/"docs/site/assets/favicon.svg"), write_to=str(source),
                     output_width=512, output_height=512)
    reader = Reader(Path(checkpoint), tmp_path, svg=True, image_size=1024,
                    budget=len(ids), tree64_decode=True)
    assert reader.read(source, 1, 0)["token_ids"] == ids[:1]
    prefix = reader.prefill.bf16("hidden").copy()
    assert hashlib.sha256(prefix.tobytes()).hexdigest() == (
        "74d16214a972844bf1648e98048cacc126fd5665114dba9f5e81c3927d3b25bb")
    # The published replay used three PyTorch workers. Multi-row prefill
    # reduction order changes the initial K/V even with an identical prefix.
    previous_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(previous_threads))
    torch.set_num_threads(3)
    entries, tensor = checkpoint_tensors(Path(checkpoint), svg=True)
    layers = [decoder_layer(entries, tensor, i) for i in range(12)]
    norm = torch.from_numpy(tensor("model.norm.weight").copy()).view(torch.bfloat16)
    head = torch.from_numpy(tensor("lm_head.weight").copy()).view(torch.bfloat16)
    caches = [[] for _ in layers]
    stage = reader.step
    rows = len(prefix)
    capacity = rows + reader.window
    cos, sin = rotation_tables(rows, reader.window)

    def evaluate(hidden, positions, index):
        x = torch.from_numpy(hidden.copy()).view(torch.bfloat16)
        for layer, weights in enumerate(layers):
            ffn = (lambda h: oracle_moe(torch, h, weights)[0]) if layer else None
            x, *_ = oracle_block(torch, x, weights, positions, ffn=ffn, cache=caches[layer],
                                 ring=(rows, reader.window, index))
        y = x[-1:].float()
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * norm
        return torch.nn.functional.linear(y, head).float().numpy()

    with torch.inference_mode():
        first = evaluate(prefix, torch.arange(rows, dtype=torch.float32), -1)
        assert first.argmax() == ids[0]
        seed = hashlib.sha256()
        writes = []
        for layer, pair in enumerate(caches):
            scope = f"layer_{layer}__" if layer else ""
            for (dst, src), value in zip((("past_key", "positioned_k"), ("past_value", "v")), pair):
                history = stage.bf16(scope + dst)
                history[:rows] = value.transpose(0, 1).reshape(rows, -1).view(torch.uint16).numpy()
                seed.update(history[:rows].tobytes())
                writes.append((history, stage.bf16(scope + src)))
        assert seed.hexdigest() == (
            "b5a7fed3766ad9232074022155d7b87c6eaed14df63c55a744deeef1d0be838c"
        ), "reference prefill K/V differs from the pinned Intel replay"
        for index, previous in enumerate(ids[:-1]):
            pos = rows + index
            token = reader.embedding[previous:previous+1]
            stage.bf16("hidden")[:] = token
            stage.bf16("cosine")[:] = cos[pos]
            stage.bf16("sine")[:] = sin[pos]
            stage.view("ranges", np.int32)[:] = (0, pos, capacity, capacity+1)
            stage.run()
            for history, fresh in writes:
                history[pos] = fresh[0]
            logits = evaluate(token, torch.tensor([pos], dtype=torch.float32), index)
            assert np.isfinite(logits).all()
            np.testing.assert_array_equal(stage.view("logits").reshape(logits.shape), logits,
                                          err_msg=f"continuation {index+1}")


def test_prefill_projection_selection():
    from version.v8.scripts.unlimited_ocr_decoder_v8 import unlimited_ocr_prefill_logits_circuit as prefill

    default = prefill(3)
    assert prefill(3, projection_reduction="fp64") == default
    with pytest.raises(ValueError, match="unsupported BF16"):
        prefill(3, projection_reduction="auto")
    with pytest.raises(ValueError, match="multiples of 64"):
        prefill(3, inner=65, projection_reduction="tree64")

    tree = prefill(3, projection_reduction="tree64")
    for op in default["block_types"]["block"]["body"]["ops"]:
        if op["kernel"] == "linear_rows_bf16_checked":
            op["kernel"] = "linear_rows_bf16_tree64_checked"
        elif op["kernel"] == "routed_swiglu_fp32_route_sum_bf16_checked":
            op["kernel"] = "routed_swiglu_tree64_fp32_route_sum_bf16_checked"
    # Attention, FP32 routing, weights, cache bindings and shapes stay identical.
    assert tree == default


@pytest.mark.parametrize("reduction,expected", [("fp64", 1 + 2**-7), ("tree64", 1)])
def test_generated_prefill_projection_rounding(tmp_path, reduction, expected):
    from tests.test_v8_unlimited_ocr_routed_prefill import set_inputs
    from version.v8.scripts.unlimited_ocr_decoder_v8 import unlimited_ocr_prefill_logits_circuit

    rows, width, inner = 2, 256, 64
    graph = unlimited_ocr_prefill_logits_circuit(
        rows, width, 2, 128, inner, 2, 1, 2, 8, retain_kv=True, projection_reduction=reduction)
    weights = {"norm.weight": bits(np.ones(width)), "lm_head.weight": bits(np.zeros((8, width)))}
    for i in range(2):
        prefix = f"layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[prefix + norm + ".weight"] = bits(np.ones(width))
        for role in "qkvo":
            weights[prefix + f"self_attn.{role}_proj.weight"] = bits(np.zeros((width, width)))
        stem = prefix + ("mlp.shared_experts." if i else "mlp.")
        for role in ("gate", "up", "down"):
            shape = (width, 128) if role == "down" else (128, width)
            weights[stem + role + "_proj.weight"] = bits(np.zeros(shape))
    weights["layers.1.mlp.gate.weight"] = np.zeros((2, width), np.float32)
    weights["layers.1.mlp.experts.gate_up"] = bits(np.zeros((2, 2*inner, width)))
    weights["layers.1.mlp.experts.down"] = bits(np.zeros((2, width, inner)))
    # The two half-ULPs disappear separately in one FP32 lane. FP64 keeps
    # both, lifting the sum above the midpoint between adjacent BF16 values.
    weights["layers.0.self_attn.v_proj.weight"][0, [0, 64, 128, 192]] = bits([1, 2**-24, 2**-24, 2**-8])
    fn, arena, view, _ = build(tmp_path, graph, weights, rows, width, 2, 128)
    set_inputs(view, bits(np.ones((rows, width))), bits(np.ones((rows, 64))), bits(np.zeros((rows, 64))))
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("v", np.uint16)[:, 0], bits([expected]*rows))
    source = (tmp_path / "generated.c").read_text()
    suffix = "_tree64" if reduction == "tree64" else ""
    assert f"ck_linear_rows_bf16{suffix}_checked(" in source
    assert f"ck_routed_swiglu{suffix}_fp32_route_sum_bf16_checked(" in source
