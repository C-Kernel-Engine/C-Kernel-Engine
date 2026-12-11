"""Check generated ZAYA attention and explicit continuation state."""

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from tests.test_v8_zaya_cca_ingress import SHARD_SHA256
from version.v8.scripts.build_zaya_cca_ingress_v8 import build_attention
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph



def check_relocated_attention(directory, library, arena, output):
    """Run the initialized graph in a relocated process with no Python runtime."""
    directory.mkdir()
    shutil.copy2(library, directory / "generated.so")
    (directory / "input.bin").write_bytes(bytes(arena))
    offset = output.ctypes.data - ctypes.addressof(arena)
    source = directory / "run.c"
    source.write_text(r"""
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int ck_zaya_cca_attention(uint8_t *, size_t);

int main(void)
{
    uint8_t *arena = aligned_alloc(64, (ARENA_BYTES + 63u) & ~(size_t)63);
    if (!arena) return 1;
    FILE *input = fopen("input.bin", "rb");
    if (!input) return 2;
    if (fread(arena, 1, ARENA_BYTES, input) != ARENA_BYTES || fgetc(input) != EOF)
        return 3;
    if (fclose(input) != 0) return 4;
    if (ck_zaya_cca_attention(arena, ARENA_BYTES) != 0) return 5;
    if (fwrite(arena + OUTPUT_OFFSET, 1, OUTPUT_BYTES, stdout) != OUTPUT_BYTES)
        return 6;
    free(arena);
    return fflush(stdout) != 0;
}
""")
    subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "run.c", "-L.", "-l:generated.so",
         "-Wl,-rpath,$ORIGIN", f"-DARENA_BYTES={len(arena)}", f"-DOUTPUT_OFFSET={offset}",
         f"-DOUTPUT_BYTES={output.nbytes}", "-o", "run"],
        cwd=directory, check=True,
    )
    observed = subprocess.run(["./run"], cwd=directory, env={"LC_ALL": "C"}, check=True, capture_output=True)
    return observed.stdout


def check_attention(root, torch, geometry, activation=None, load_weights=None, publisher=None):
    rng = torch.Generator().manual_seed(660)
    rows = 6
    graph, config, schema = build_attention(rows, **geometry)
    weights = (load_weights(schema) if load_weights else
               {name: (torch.randn(shape, generator=rng) * 0.19).bfloat16() for name, (shape, _) in schema.items()})
    heads, kv_heads, dim = (config[key] for key in ("num_heads", "num_kv_heads", "head_dim"))
    rotary_dim = geometry.get("rotary_dim", 64)
    inputs = activation if activation is not None else (
        torch.randn((rows, config["embed_dim"]), generator=rng) * 0.25).bfloat16()
    angles = torch.arange(rows)[:, None] * (5000000.0 ** (-torch.arange(0, rotary_dim, 2) / rotary_dim))[None]
    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
    if publisher is not None:
        cosine, sine, publisher_output = publisher(inputs, weights)

    def bits(tensor):
        return tensor.contiguous().view(torch.uint16).numpy()

    payload = {name: bits(value) for name, value in weights.items()}

    def compile_at(directory, n, prefix_rows=0):
        directory.mkdir()
        graph, config, schema = build_attention(n, prefix_rows=prefix_rows, **geometry)
        run, arena, view, _ = compile_checked_weight_graph(directory, graph, payload, schema, source_config=config)
        dependencies = subprocess.check_output(["readelf", "-d", str(directory / "generated.so")], text=True).lower()
        assert all(name not in dependencies for name in ("mkl", "dnnl", "torch", "openblas"))
        return lambda: run(arena, len(arena)), view, arena

    def bind(view, start, stop, earlier=None):
        view("input", np.uint16)[:] = bits(inputs[start:stop])
        view("cosine", np.uint16)[:] = bits(cosine[start:stop])
        view("sine", np.uint16)[:] = bits(sine[start:stop])
        limits = np.arange(start + 1, stop + 1, dtype=np.int32)
        view("ranges", np.int32)[:] = np.stack((np.zeros_like(limits), limits, limits, limits), axis=1)
        for name in ("qk_history", "v_history"):
            view(name, np.uint16).fill(0)
        if earlier:
            for dest, src in (("qk_history", "qk_next_history"), ("v_history", "v_next_history"),
                              ("prefix_key", "key_rotary"), ("prefix_value", "v_mixed")):
                view(dest, np.uint16)[:] = earlier(src, np.uint16)

    run, full, arena = compile_at(root / "full", rows)
    bind(full, 0, rows)
    output = full("attention_output", np.uint16)
    if publisher is not None or load_weights is None:
        native = check_relocated_attention(root / "relocated", root / "full/generated.so", arena, output)
    else:
        native = None
    assert run() == 0
    if native is not None:
        assert native == output.tobytes()

    def tensor(name, shape):
        return torch.from_numpy(full(name, np.uint16).copy()).view(torch.bfloat16).reshape(shape)

    q = tensor("q", (rows, heads, dim))
    k = tensor("k", (rows, kv_heads, dim))
    m = tensor("qk_mixed", (rows, (heads + kv_heads) * dim))
    q_residual = (q + k.repeat_interleave(heads // kv_heads, dim=1)) * 0.5
    k_residual = q_residual.reshape(rows, kv_heads, heads // kv_heads, dim).mean(dim=2)
    qm = q_residual + m[:, :heads * dim].view(q.shape)
    km = k_residual + m[:, heads * dim:].view(k.shape)

    def normalize(x):
        return x * (dim ** 0.5 / x.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.bfloat16).eps))

    qn = normalize(qm)
    kn = normalize(km) * weights["self_attn.qk_norm.temp"][None, :, None]
    torch.testing.assert_close(tensor("query_normalized", q.shape), qn, rtol=0.008, atol=0.001)
    torch.testing.assert_close(tensor("key_normalized", k.shape), kn, rtol=0.008, atol=0.001)

    def rotate(x):
        a, b = x[..., :rotary_dim].chunk(2, dim=-1)
        rotated = torch.cat((a * cosine[:, None] - b * sine[:, None],
                             b * cosine[:, None] + a * sine[:, None]), dim=-1)
        return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)

    qr, kr = tensor("query_rotary", q.shape), tensor("key_rotary", k.shape)
    np.testing.assert_array_equal(bits(qr), bits(rotate(tensor("query_normalized", q.shape))))
    np.testing.assert_array_equal(bits(kr), bits(rotate(tensor("key_normalized", k.shape))))
    values = tensor("v_mixed", k.shape)
    key = kr.repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
    value = values.repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
    scores = (qr.transpose(0, 1) @ key.transpose(1, 2)) * (dim ** -0.5)
    causal = torch.ones((rows, rows), dtype=torch.bool).tril()
    probability = scores.masked_fill(~causal, -torch.inf).float().softmax(dim=-1).bfloat16()
    context = (probability @ value).transpose(0, 1).reshape(rows, heads * dim)
    torch.testing.assert_close(tensor("context", context.shape), context, rtol=0.008, atol=0.001)
    expected = torch.nn.functional.linear(tensor("context", context.shape), weights["self_attn.o_proj.weight"])
    actual = tensor("attention_output", expected.shape)
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.001)

    if publisher is not None:
        error = (actual.float() - publisher_output.float()).abs()
        print(f"Publisher eager attention output max_abs={error.max():.8g} "
              f"rmse={error.square().mean().sqrt():.8g}")
        torch.testing.assert_close(actual, publisher_output, rtol=0.016, atol=0.002)

    first_run, first, _ = compile_at(root / "prefill", 4)
    step, tail, _ = compile_at(root / "append", 2, 4)
    bind(first, 0, 4)
    assert first_run() == 0
    bind(tail, 4, 6, first)
    assert step() == 0
    for name in ("key_rotary", "v_mixed", "attention_output"):
        np.testing.assert_array_equal(full(name, np.uint16)[4:], tail(name, np.uint16))
    print("Generated prefill and cached append match unsplit execution bit for bit")


def test_generated_zaya_attention(tmp_path):
    torch = pytest.importorskip("torch")
    check_attention(tmp_path, torch, {"width": 17, "heads": 4, "kv_heads": 2, "head_dim": 8, "rotary_dim": 4})


def test_released_zaya_attention(tmp_path):
    shard = os.environ.get("CK_ZAYA_LAYER0_SHARD")
    fixture = os.environ.get("CK_ZAYA_TEXT_REFERENCE")
    if not shard or not fixture:
        pytest.skip("pinned ZAYA layer-zero shard and publisher prompt capture are required")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    with Path(shard).open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SHARD_SHA256
    with np.load(fixture, allow_pickle=False) as source:
        hidden = torch.from_numpy(source["layer0_prefill_bf16"][0].copy()).view(torch.bfloat16)

    def weights(schema):
        with safe_open(shard, framework="pt", device="cpu") as source:
            return {name: source.get_tensor("model.layers.0." + name) for name in schema}

    check_attention(tmp_path, torch, {}, activation=hidden, load_weights=weights)


def test_publisher_zaya_attention(tmp_path):
    checkpoint = os.environ.get("CK_ZAYA_CHECKPOINT")
    fixture = os.environ.get("CK_ZAYA_TEXT_REFERENCE")
    if not checkpoint or not fixture:
        pytest.skip("pinned ZAYA checkpoint directory and publisher prompt capture are required")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.14.1")
    if transformers.__version__ != "5.14.1":
        pytest.skip("publisher attention replay pins Transformers 5.14.1")
    from safetensors import safe_open
    from transformers.models.zaya.configuration_zaya import ZayaConfig
    from transformers.models.zaya.modeling_zaya import ZayaAttention, ZayaRMSNorm, ZayaRotaryEmbedding

    shard = Path(checkpoint) / "model-00001-of-00041.safetensors"
    with shard.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == SHARD_SHA256
    with np.load(fixture, allow_pickle=False) as source:
        hidden = torch.from_numpy(source["layer0_prefill_bf16"][0].copy()).view(torch.bfloat16)

    def weights(schema):
        with safe_open(shard, framework="pt", device="cpu") as source:
            return {name: source.get_tensor("model.layers.0." + name) for name in schema}

    @torch.inference_mode()
    def publisher(inputs, tensors):
        config = ZayaConfig.from_pretrained(checkpoint, local_files_only=True)
        config._attn_implementation = "eager"
        norm = ZayaRMSNorm(config.hidden_size, config.rms_norm_eps).bfloat16().eval()
        norm.load_state_dict({"weight": tensors["input_layernorm.weight"]})
        layer = ZayaAttention(config, layer_idx=0).bfloat16().eval()
        layer.load_state_dict({name.removeprefix("self_attn."): value
                               for name, value in tensors.items() if name.startswith("self_attn.")})
        hidden = norm(inputs.unsqueeze(0))
        rows = inputs.shape[0]
        position = ZayaRotaryEmbedding(config)(hidden, torch.arange(rows)[None], layer_type=config.layer_types[0])
        mask = torch.full((1, 1, rows, rows), -torch.inf, dtype=torch.bfloat16).triu(1)
        out, _ = layer(hidden, attention_mask={"causal": mask}, position_embeddings=position)
        cosine, sine = (table[0].chunk(2, dim=-1)[0].contiguous() for table in position)
        return cosine, sine, out[0]

    check_attention(tmp_path, torch, {}, activation=hidden, load_weights=weights, publisher=publisher)
