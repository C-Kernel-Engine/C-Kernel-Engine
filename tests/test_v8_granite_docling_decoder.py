"""Generated Docling causal GQA, BF16 residuals, and explicit K/V continuation."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_decoder_v8 import granite_docling_text_block_circuit


PREFIX = "model.text_model.layers.0."


def build(folder, geometry, weights, past=0):
    rows, width, heads, kv_heads, inner = geometry
    graph = granite_docling_text_block_circuit(*geometry, past_rows=past)
    return compile_text(folder, geometry, weights, graph, past)


def compile_text(folder, geometry, weights, graph, past):
    rows, width, heads, kv_heads, inner = geometry
    dtypes = dict.fromkeys(graph["activation_buffers"], "bf16") | {"ranges": "i32"}
    if "input_token_rows" in dtypes:
        dtypes["input_token_rows"] = "i32"
    if "logits" in dtypes:
        dtypes["logits"] = "fp32"
    folder.mkdir(parents=True, exist_ok=True)
    return compile_checked_weight_graph(
        folder, graph, weights, {name: (list(x.shape), "BF16") for name, x in weights.items()},
        source_config={"num_layers": 1, "embed_dim": width, "num_heads": heads,
                       "num_kv_heads": kv_heads, "head_dim": width // heads,
                       "intermediate_size": inner, "context_length": rows + past,
                       "max_seq_len": rows + past, "activation_buffer_dtypes": dtypes},
    )


def load_inputs(view, hidden, cosine, sine, *, past=0):
    view("hidden", np.uint16)[:] = hidden
    view("cosine", np.uint16)[:] = cosine
    view("sine", np.uint16)[:] = sine
    for i, row in enumerate(view("ranges", np.int32)):
        row[:] = (0, past + i + 1, past + i + 1, past + i + 1)


def test_generated_causal_block_and_cached_continuation(tmp_path):
    rows, width, heads, kv_heads, inner = (4, 8, 4, 2, 12)
    weights = {PREFIX + n + ".weight": bits(np.ones(width)) for n in
               ("input_layernorm", "post_attention_layernorm")}
    eye = np.eye(width)
    for name, matrix in {"q": eye, "k": eye[:4], "v": eye[4:], "o": eye}.items():
        weights[PREFIX + f"self_attn.{name}_proj.weight"] = bits(matrix)
    for name, shape in (("gate", (inner, width)), ("up", (inner, width)), ("down", (width, inner))):
        weights[PREFIX + f"mlp.{name}_proj.weight"] = bits(np.zeros(shape))
    hidden = bits([[1, -1, 1, -1, 1, 1, -1, -1], [-1, 1, 1, -1, 1, -1, 1, -1],
                   [1, -1, -1, 1, -1, 1, 1, -1], [1, 1, -1, -1, 1, -1, -1, 1]])
    angles = np.arange(rows, dtype=np.float32)[:, None]
    cosine, sine = bits(np.cos(angles)), bits(np.sin(angles))
    fn, arena, view, _ = build(tmp_path / "prefill", (rows, width, heads, kv_heads, inner), weights)
    load_inputs(view, hidden, cosine, sine)
    assert fn(arena, len(arena)) == 0
    output = view("output", np.uint16).copy()
    assert not np.array_equal(output, hidden)
    # With only the first key visible each group must broadcast its own value.
    first_context = np.repeat(fp32(hidden[:1, 4:]).reshape(2, 2), 2, axis=0).reshape(-1)
    np.testing.assert_array_equal(view("context", np.uint16)[0], bits(first_context))
    np.testing.assert_array_equal(output[0], bits(fp32(hidden[0]) + fp32(bits(first_context * 0.263))))

    run, cache, cached, _ = build(
        tmp_path / "cached", (1, width, heads, kv_heads, inner), weights, past=rows - 1,
    )
    load_inputs(cached, hidden[-1:], cosine[-1:], sine[-1:], past=rows - 1)
    for slot, name in (("past_key", "positioned_k"), ("past_value", "v")):
        cached(slot, np.uint16)[:] = view(name, np.uint16)[:-1]
    assert run(cache, len(cache)) == 0
    for name in ("positioned_k", "v", "context", "output"):
        np.testing.assert_array_equal(cached(name, np.uint16), view(name, np.uint16)[-1:])
    cached("ranges", np.int32)[0, -1] = rows + 1
    assert run(cache, len(cache)) != 0
    np.testing.assert_array_equal(cached("output", np.uint16), output[-1:])


@pytest.mark.parametrize("geometry,past", [((4, 8, 4, 3, 12), 0), ((4, 12, 4, 2, 12), 0),
                                         ((2, 8, 4, 2, 12), 3), ((1, 8, 4, 2, 12), 32768)])
def test_rejects_unsupported_text_geometry(geometry, past):
    with pytest.raises(ValueError, match="Docling text block geometry"):
        granite_docling_text_block_circuit(*geometry, past_rows=past)


def released_text_weights(root):
    header = (root / "header.json").read_bytes()
    raw = (root / "text-block-0.bf16").read_bytes()
    assert hashlib.sha256(header).hexdigest() == "c48e64ec689753df61a785f998a9d03c2db68c91ba8959a81d42c0560038eeb5"
    assert hashlib.sha256(raw).hexdigest() == "f7a6258523f598794a51795fef256c018f0037c084047cf7aeb6403ffcce00fb"
    result = {}
    for name, desc in json.loads(header).items():
        if name.startswith(PREFIX):
            start, end = (offset - 274224132 for offset in desc["data_offsets"])
            assert desc["dtype"] == "BF16" and 0 <= start < end <= len(raw)
            result[name] = np.frombuffer(raw[start:end], dtype="<u2").astype(np.uint16).reshape(desc["shape"])
    assert len(result) == 9
    return result


def test_released_text_block_against_eager_pytorch(tmp_path):
    root = os.environ.get("CK_GRANITE_DOCLING_DECODER_ASSETS")
    if not root:
        pytest.skip("optional released Docling text block weights not configured")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    weights = released_text_weights(Path(root))
    rows, width, heads, kv_heads, inner = geometry = (69, 1024, 16, 4, 2048)
    dim = width // heads
    def get(name):
        return torch.from_numpy(weights[PREFIX + name + ".weight"]).view(torch.bfloat16)
    hidden = (torch.randn(rows, width, generator=torch.Generator().manual_seed(1403)) * 0.25).bfloat16()
    inv = 1.0 / (1e7 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(rows).float()[:, None] * inv
    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()

    def norm(x, name):
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)).bfloat16() * get(name)

    def rotate(x, count):
        left, right = x.view(rows, count, dim).chunk(2, dim=-1)
        c, s = cosine[:, None], sine[:, None]
        return torch.cat((left * c - right * s, right * c + left * s), dim=-1)

    with torch.inference_mode():
        x = norm(hidden, "input_layernorm")
        q, k, v = [F.linear(x, get(f"self_attn.{p}_proj")) for p in ("q", "k", "v")]
        q, k = rotate(q, heads), rotate(k, kv_heads)
        kh = k.transpose(0, 1).repeat_interleave(heads // kv_heads, 0)
        vh = v.view(rows, kv_heads, dim).transpose(0, 1).repeat_interleave(heads // kv_heads, 0)
        logits = q.transpose(0, 1) @ kh.transpose(-1, -2) * 0.015625
        logits.masked_fill_(torch.ones(rows, rows, dtype=torch.bool).triu(1), -torch.inf)
        context = (logits.softmax(-1, dtype=torch.float32).bfloat16() @ vh).transpose(0, 1).reshape(rows, width)
        post = hidden + F.linear(context, get("self_attn.o_proj")) * 0.263
        x = norm(post, "post_attention_layernorm")
        down = F.linear(F.silu(F.linear(x, get("mlp.gate_proj"))) * F.linear(x, get("mlp.up_proj")),
                        get("mlp.down_proj"))
        expected = post + down * 0.263
    fn, arena, view, _ = build(tmp_path, geometry, weights)
    load_inputs(view, *(x.view(torch.uint16).numpy() for x in (hidden, cosine, sine)))
    assert fn(arena, len(arena)) == 0
    for name, ref in (("positioned_k", k.reshape(rows, -1)), ("v", v),
                      ("context", context), ("output", expected)):
        error = fp32(view(name, np.uint16)) - ref.float().numpy()
        peak, rms = np.abs(error).max(), np.sqrt(np.mean(error ** 2))
        print(f"{name}: max_abs={peak:.9g}, rmse={rms:.9g}")
        assert peak <= 0.03125 and rms <= 0.002, name
