"""Compare a complete generated Conformer block across cache continuation."""
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_attention_relative_ranges_checked import oracle as attention_oracle
from version.v8.scripts.build_nemotron_asr_conformer_block import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def request(tmp_path, packet, chunks, *, heads, width, inner, taps):
    history = 0
    conv_history = np.zeros((width, taps - 1), dtype=np.float32)
    retained = {}
    for index, chunk in enumerate(chunks):
        rows = len(chunk["block_input"])
        graph, config, declaration = build_circuit(rows, history, width=width, heads=heads, inner=inner, taps=taps)
        weights = {name: packet["weight." + name].reshape(shape) for name, (shape, _) in declaration.items()
                   if name not in ("conv.depthwise_conv.bias", "constant.macaron_half")}
        # The shared checked depthwise provider takes an explicit bias vector.
        weights["conv.depthwise_conv.bias"] = np.zeros(width, dtype=np.float32)
        weights["constant.macaron_half"] = np.full(width, 0.5, dtype=np.float32)
        folder = tmp_path / str(index)
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(folder, graph, weights, declaration, source_config=config)
        view("input")[:] = chunk["block_input"]
        view("relative_input")[:] = chunk["relative_input"]
        view("content_bias")[:] = packet["bias_u"].reshape(-1)
        view("position_bias")[:] = packet["bias_v"].reshape(-1)
        view("conv_history")[:] = conv_history
        for name, payload in retained.items():
            view(name + "_history")[:] = payload
        for row, mask in enumerate(chunk["mask"]):
            keys = np.flatnonzero(mask)
            assert len(keys) and np.all(np.diff(keys) == 1)
            start, end = keys[0], keys[-1] + 1
            view("ranges", np.int32)[row] = [start, end, end, end]
        assert run(arena, len(arena)) == 0
        for site, name in (("q", "q"), ("k", "k"), ("v", "v"), ("relative", "relative"),
                           ("context", "context"), ("output", "block_output")):
            actual, expected = view(site), chunk[name]
            delta = np.max(np.abs(actual - expected))
            print(f"chunk {index} {site}: max abs {delta:.8g}")
            np.testing.assert_allclose(actual, expected, atol=7e-5, rtol=2e-5)
        conv_history = np.concatenate((conv_history, view("glu")), axis=-1)[:, 1 - taps:].copy()
        retained = {name: view(name if history else short).copy()
                    for name, short in (("key", "k"), ("value", "v"))}
        history += rows
        initial = view("output").copy()
        original = view("conv_history")[0, 0]
        view("conv_history")[0, 0] = np.nan
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("output"), initial)
        view("conv_history")[0, 0] = original
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("output"), initial)


def test_generated_small_conformer(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    width, heads, inner, taps = 12, 3, 17, 5
    _, _, declaration = build_circuit(2, 0, width=width, heads=heads, inner=inner, taps=taps)
    rng = np.random.default_rng(440)

    def random(shape):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(0.2)

    packet = {"weight." + name: random(shape) for name, (shape, _) in declaration.items()}
    packet.update(bias_u=random((width,)), bias_v=random((width,)))
    conv_history = torch.zeros(width, taps - 1)
    keys, values, chunks = [], [], []

    def load(name):
        return torch.from_numpy(packet["weight." + name])

    def norm(value, stem):
        return F.layer_norm(value, (width,), load(stem + ".weight"), load(stem + ".bias"))

    def project(value, stem):
        return F.linear(value, load(stem + ".weight"))

    def ff(value, index):
        hidden = norm(value, f"norm_feed_forward{index}")
        hidden = F.silu(project(hidden, f"feed_forward{index}.linear1"))
        return value + 0.5 * project(hidden, f"feed_forward{index}.linear2")

    for rows in (2, 3):
        original = torch.from_numpy(random((rows, width)))
        value = ff(original, 1)
        normalized = norm(value, "norm_self_att")
        q, k, v = [project(normalized, f"self_attn.{role}_proj") for role in ("q", "k", "v")]
        keys.append(k)
        values.append(v)
        memory = sum(len(part) for part in keys)
        rel_input = torch.from_numpy(random((2 * memory - 1, width)))
        rel = project(rel_input, "self_attn.relative_k_proj")
        ranges = np.tile([0, memory, memory, memory], (rows, 1)).astype(np.int32)
        context = attention_oracle({"query": q.numpy(), "key": torch.cat(keys).numpy(),
            "value": torch.cat(values).numpy(), "relative_key": rel.numpy(), "content_bias": packet["bias_u"],
            "position_bias": packet["bias_v"], "output": np.empty((rows, width)), "ranges": ranges},
            heads, heads, width // heads, (width // heads) ** -0.5)
        value = value + project(torch.from_numpy(context), "self_attn.o_proj")
        glu = F.glu(project(norm(value, "norm_conv"), "conv.pointwise_conv1"), dim=-1).T
        conv_rows = torch.cat((conv_history, glu), dim=-1)
        convolved = F.conv1d(conv_rows[None], load("conv.depthwise_conv.weight")[:, None],
                             groups=width)[0].T
        conv_history = conv_rows[:, 1 - taps:]
        value = value + project(F.silu(norm(convolved, "conv.norm")), "conv.pointwise_conv2")
        chunks.append(dict(block_input=original.numpy(), relative_input=rel_input.numpy(), q=q.numpy(),
                           k=k.numpy(), v=v.numpy(), relative=rel.numpy(), context=context,
                           mask=np.ones((rows, memory), dtype=bool), block_output=norm(ff(value, 2), "norm_out").numpy()))
    request(tmp_path, packet, chunks, heads=heads, width=width, inner=inner, taps=taps)


@pytest.mark.parametrize("lookahead", [1, 6])
def test_released_block(tmp_path, lookahead):
    filename = os.environ.get("CK_NEMOTRON_ASR_CONFORMER_REFERENCE")
    if not filename or not Path(filename).is_file():
        pytest.skip("pinned released Nemotron Conformer capture unavailable")
    with np.load(filename, allow_pickle=False) as stored:
        packet = {name: stored[name] for name in stored}
        chunks = [{name: packet[f"lk{lookahead}_{index}_{name}"]
                   for name in ("block_input", "relative_input", "q", "k", "v", "relative", "context", "mask", "block_output")}
                  for index in (0, 1)]
        request(tmp_path, packet, chunks, heads=8, width=1024, inner=4096, taps=9)
