"""Generated Docling prefill, packed taps, and tied vocabulary readout."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_granite_docling_decoder import compile_text, load_inputs
from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.granite_docling_decoder_v8 import granite_docling_text_logits_circuit


STEM = "model.text_model."
READOUT = STEM + "embed_tokens.weight"
FINAL_NORM = STEM + "norm.weight"


def test_generated_taps_change_only_visual_rows_and_use_tied_readout(tmp_path):
    rows, width, heads, groups, inner = shape = (4, 8, 4, 2, 12)
    vocab = 4
    graph = granite_docling_text_logits_circuit(*shape, layers=3, vocab=vocab, visual_start=1, visual_rows=2)
    weights = {FINAL_NORM: bits(np.ones(width)), READOUT: bits(np.eye(vocab, width))}
    for layer in range(3):
        stem = f"{STEM}layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[stem + name + ".weight"] = bits(np.full(width, layer + 1))
        for name, dims in {
            "self_attn.q_proj": (width, width), "self_attn.k_proj": (4, width),
            "self_attn.v_proj": (4, width), "self_attn.o_proj": (width, width),
            "mlp.gate_proj": (inner, width), "mlp.up_proj": (inner, width),
            "mlp.down_proj": (width, inner),
        }.items():
            active = name in {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}
            weights[stem + name + ".weight"] = bits(np.eye(*dims) if active else np.zeros(dims))
    fn, arena, view, _ = compile_text(tmp_path, shape, weights, graph, 0)
    hidden = np.tile([1, -1] * (width // 2), (rows, 1))
    load_inputs(view, bits(hidden), bits(np.ones((rows, 1))), bits(np.zeros((rows, 1))))
    expected = 12 * hidden
    for layer in range(3):
        tap = np.full((2, width), layer + 1)
        view(f"deepstack_{layer}", np.uint16)[:] = bits(tap)
        expected[1:3] += tap
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("inject_2__joined", np.uint16), bits(expected))
    np.testing.assert_array_equal(view("logits"), [[0.25, -0.25, 0.25, -0.25]])

    step = (1, width, heads, groups, inner)
    cached_graph = granite_docling_text_logits_circuit(*step, layers=3, vocab=vocab, past_rows=rows - 1)
    cached_run, cached_arena, cached, _ = compile_text(tmp_path / "cached", step, weights, cached_graph, rows - 1)
    load_inputs(cached, bits(hidden[-1:]), bits([[1]]), bits([[0]]), past=rows - 1)
    for tag in ("", "layer_1__", "layer_2__"):
        for past, current in (("past_key", "positioned_k"), ("past_value", "v")):
            history = view(tag + current, np.uint16)[:-1]
            assert np.any(history)
            cached(tag + past, np.uint16)[:] = history
    assert cached_run(cached_arena, len(cached_arena)) == 0
    np.testing.assert_array_equal(cached("logits"), view("logits"))
    for tag in ("", "layer_1__", "layer_2__"):
        for slot in ("positioned_k", "v"):
            np.testing.assert_array_equal(cached(tag + slot, np.uint16), view(tag + slot, np.uint16)[-1:])

    # Moving the same tap span over the readout position must change logits.
    changed = granite_docling_text_logits_circuit(*shape, layers=3, vocab=vocab, visual_start=2, visual_rows=2)
    run, buf, ports, _ = compile_text(tmp_path / "last_image", shape, weights, changed, 0)
    load_inputs(ports, bits(hidden), bits(np.ones((rows, 1))), bits(np.zeros((rows, 1))))
    for layer in range(3):
        ports(f"deepstack_{layer}", np.uint16)[:] = view(f"deepstack_{layer}", np.uint16)
    assert run(buf, len(buf)) == 0
    assert not np.array_equal(ports("logits"), view("logits"))


def released_weights(root):
    header = (root / "header.json").read_bytes()
    assert hashlib.sha256(header).hexdigest() == "c48e64ec689753df61a785f998a9d03c2db68c91ba8959a81d42c0560038eeb5"
    file = root / "text-decoder.bf16"
    with file.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == "e1812be2659df1bbfe615713b6e246d8760f1ccab102ed47b4a47d2d371fc9ed"
    payload = np.memmap(file, dtype="<u2", mode="c")
    result = {}
    for name, entry in json.loads(header).items():
        if name not in (READOUT, FINAL_NORM) and not name.startswith(STEM + "layers."):
            continue
        start, end = (n - 201732 for n in entry["data_offsets"])
        assert entry["dtype"] == "BF16" and 0 <= start < end <= payload.nbytes and (start | end) % 2 == 0
        result[name] = payload[start // 2:end // 2].reshape(entry["shape"])
    assert len(result) == 28 * 9 + 2
    return result


def test_released_prefill_logits_with_packed_taps(tmp_path):
    root = os.environ.get("CK_GRANITE_DOCLING_TEXT_STACK_ASSETS")
    if not root:
        pytest.skip("optional full released Docling text stack not configured")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    weights = released_weights(Path(root))
    rows, width, heads, groups, inner = shape = (69, 1024, 16, 4, 2048)
    start, count = 2, 64
    g = torch.Generator().manual_seed(1405)
    hidden = (torch.randn(rows, width, generator=g) * 0.125).bfloat16()
    taps = [(torch.randn(count, width, generator=g) * 0.125).bfloat16() for _ in range(3)]
    dim = width // heads
    inv = 1.0 / (1e7 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(rows).float()[:, None] * inv
    cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
    mask = torch.ones(rows, rows, dtype=torch.bool).triu(1)

    def param(name):
        return torch.from_numpy(weights[name]).view(torch.bfloat16)

    def norm(x, name):
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)).bfloat16() * param(name)

    def rotate(x, count):
        a, b = x.view(rows, count, dim).chunk(2, dim=-1)
        return torch.cat((a * cos[:, None] - b * sin[:, None], b * cos[:, None] + a * sin[:, None]), dim=-1)

    def reference():
        x = hidden * 12
        for layer in range(28):
            stem = f"{STEM}layers.{layer}."
            n = norm(x, stem + "input_layernorm.weight")
            q, k, v = (F.linear(n, param(stem + f"self_attn.{p}_proj.weight")) for p in ("q", "k", "v"))
            q = rotate(q, heads).transpose(0, 1)
            k = rotate(k, groups).transpose(0, 1).repeat_interleave(heads // groups, 0)
            v = v.view(rows, groups, dim).transpose(0, 1).repeat_interleave(heads // groups, 0)
            scores = (q @ k.transpose(-1, -2) * 0.015625).masked_fill_(mask, -torch.inf)
            ctx = (scores.softmax(-1, dtype=torch.float32).bfloat16() @ v).transpose(0, 1).reshape(rows, width)
            x = x + F.linear(ctx, param(stem + "self_attn.o_proj.weight")) * 0.263
            n = norm(x, stem + "post_attention_layernorm.weight")
            gate, up = (F.linear(n, param(stem + f"mlp.{p}_proj.weight")) for p in ("gate", "up"))
            x = x + F.linear(F.silu(gate) * up, param(stem + "mlp.down_proj.weight")) * 0.263
            if layer < len(taps):
                x[start:start + count] += taps[layer]
        return (F.linear(norm(x[-1:], FINAL_NORM), param(READOUT)) / 4).float().numpy()

    graph = granite_docling_text_logits_circuit(*shape, visual_start=start, visual_rows=count)
    fn, arena, view, _ = compile_text(tmp_path, shape, weights, graph, 0)
    load_inputs(view, *(x.view(torch.uint16).numpy() for x in (hidden, cos, sin)))
    for i, tap in enumerate(taps):
        view(f"deepstack_{i}", np.uint16)[:] = tap.view(torch.uint16).numpy()
    with torch.inference_mode():
        assert fn(arena, len(arena)) == 0
        reference()
        timings = []
        for _ in range(3):
            clock = perf_counter()
            assert fn(arena, len(arena)) == 0
            cke = perf_counter() - clock
            clock = perf_counter()
            expected = reference()
            timings.append((cke, perf_counter() - clock))
    logits = view("logits")
    error = logits - expected
    peak, rms = np.abs(error).max(), np.sqrt(np.mean(error ** 2))
    print(f"max_abs={peak:.9g}, rmse={rms:.9g}, top1={logits.argmax()}/{expected.argmax()}, "
          f"warm prefill seconds (CKE, eager PyTorch): {timings}")
    assert np.isfinite(logits).all()
    # Preserve the measured comparison without inventing a model acceptance threshold.
